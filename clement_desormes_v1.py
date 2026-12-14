#!/usr/bin/env python3
"""
PyQt6 Controller, Leak-Calibrated Nonlinear Curve Fitter & Vent-Sweep Analyzer
for the Automated Clement-Desormes Apparatus (RP2040-Zero over USB Serial).

Includes:
- In-situ leak-rate calibration k_leak from the equilibrated tail of HOLD_P1
- Analytical leak deconvolution Q(t) = P_rec(t) * exp(+k_leak * t) during RECOVERY
- Direct first-principles finite-blowdown correction factor F
- Single-run, multi-run batch, and automated Vent-Cutoff Sweep mode
"""
import sys
import csv
import time
from datetime import datetime
import numpy as np
from scipy.optimize import curve_fit
import serial
import serial.tools.list_ports

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QLabel, QPushButton, QComboBox,
    QDoubleSpinBox, QSpinBox, QLineEdit, QCheckBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QFileDialog, QMessageBox,
    QSplitter, QStatusBar
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


def recovery_exp_model(t, p3, dp, tau):
    """Q(t) = P3 - (P3 - P2) * exp(-t / tau), where dp = P3 - P2."""
    return p3 - dp * np.exp(-t / tau)


class SerialWorker(QThread):
    sample_received = pyqtSignal(float, str, int, float)  # t_s, phase, raw, kpa
    info_received = pyqtSignal(str)
    cycle_finished = pyqtSignal(list, dict)               # rows, meta
    error_occurred = pyqtSignal(str)

    def __init__(self, port, baud, cmd_str):
        super().__init__()
        self.port = port
        self.baud = baud
        self.cmd_str = cmd_str
        self._abort_requested = False

    def request_abort(self):
        self._abort_requested = True

    def run(self):
        rows = []
        meta = {}
        try:
            with serial.Serial(self.port, self.baud, timeout=0.5) as ser:
                time.sleep(0.25)
                ser.reset_input_buffer()
                ser.write((self.cmd_str.strip() + "\n").encode("utf-8"))

                while True:
                    if self._abort_requested:
                        ser.write(b"STOP\n")
                        self.info_received.emit("STOP command sent to RP2040.")
                        break

                    raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not raw_line:
                        continue

                    if raw_line.startswith("DATA,"):
                        parts = raw_line.split(",")
                        if len(parts) == 5:
                            t_s = int(parts[1]) / 1000.0
                            phase = parts[2]
                            raw_adc = int(parts[3])
                            kpa = float(parts[4])
                            rows.append((t_s, phase, raw_adc, kpa))
                            self.sample_received.emit(t_s, phase, raw_adc, kpa)
                    elif raw_line.startswith("INFO,") or raw_line.startswith("WARN,"):
                        self.info_received.emit(raw_line)
                        parts = raw_line.split(",")
                        if len(parts) >= 3 and parts[1] == "VENT_CLOSED_MS":
                            meta["vent_ms"] = int(parts[2])
                        if raw_line in ("INFO,CYCLE_DONE", "INFO,ABORTED", "INFO,STOPPED"):
                            break

            if rows and not self._abort_requested:
                self.cycle_finished.emit(rows, meta)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8.4, 7.0), dpi=110)
        self.ax_full = self.fig.add_subplot(2, 1, 1)
        self.ax_rec = self.fig.add_subplot(2, 1, 2)
        self.fig.subplots_adjust(hspace=0.38, left=0.10, right=0.97, top=0.93, bottom=0.09)
        super().__init__(self.fig)


class ClementDesormesWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Automated Clément-Desormes Controller & Analyzer (v3 — Leak-Calibrated + Vent Sweep)")
        self.resize(1380, 840)

        self.worker = None
        self.runs = []
        self.live_t = []
        self.live_p = []

        # Batch / Sweep queue state
        self.run_queue = []      # List of dicts: {"vent_tol": float, "label": str}
        self.batch_total = 1
        self.batch_completed = 0
        self.batch_active = False
        self.rest_remaining_s = 0.0
        self.rest_timer = QTimer(self)
        self.rest_timer.setInterval(200)
        self.rest_timer.timeout.connect(self._on_rest_tick)

        self._build_ui()
        self.refresh_ports()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # --- LEFT PANEL ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)

        # 1. Hardware Connection Group
        conn_group = QGroupBox("RP2040-Zero USB Connection")
        conn_grid = QGridLayout(conn_group)
        conn_grid.addWidget(QLabel("Serial Port:"), 0, 0)
        self.port_combo = QComboBox()
        conn_grid.addWidget(self.port_combo, 0, 1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh_ports)
        conn_grid.addWidget(self.refresh_btn, 0, 2)
        left_layout.addWidget(conn_group)

        # 2. Cycle & Vent-Sweep Parameters Group
        param_group = QGroupBox("Cycle, Batch & Vent-Sweep Parameters")
        p_grid = QGridLayout(param_group)

        self.target_spin = QDoubleSpinBox()
        self.target_spin.setRange(2.0, 16.5)
        self.target_spin.setSingleStep(0.5)
        self.target_spin.setValue(8.5)
        self.target_spin.setSuffix(" kPa")

        self.hold_spin = QDoubleSpinBox()
        self.hold_spin.setRange(5.0, 120.0)
        self.hold_spin.setSingleStep(1.0)
        self.hold_spin.setValue(30.0)  # Default 30 s for clean k_leak extraction
        self.hold_spin.setSuffix(" s")

        self.vent_tol_spin = QDoubleSpinBox()
        self.vent_tol_spin.setRange(0.01, 2.50)
        self.vent_tol_spin.setSingleStep(0.02)
        self.vent_tol_spin.setDecimals(3)
        self.vent_tol_spin.setValue(0.040)
        self.vent_tol_spin.setSuffix(" kPa")

        self.rec_spin = QDoubleSpinBox()
        self.rec_spin.setRange(5.0, 120.0)
        self.rec_spin.setSingleStep(1.0)
        self.rec_spin.setValue(20.0)  # Default 20 s (~5 tau_th)
        self.rec_spin.setSuffix(" s")

        self.hz_spin = QSpinBox()
        self.hz_spin.setRange(2, 40)
        self.hz_spin.setValue(20)
        self.hz_spin.setSuffix(" Hz")

        self.num_runs_spin = QSpinBox()
        self.num_runs_spin.setRange(1, 50)
        self.num_runs_spin.setValue(2)
        self.num_runs_spin.setSuffix(" run(s) / point")
        self.num_runs_spin.valueChanged.connect(self._update_run_button_label)

        self.rest_spin = QDoubleSpinBox()
        self.rest_spin.setRange(0.0, 120.0)
        self.rest_spin.setSingleStep(1.0)
        self.rest_spin.setValue(15.0)
        self.rest_spin.setSuffix(" s")

        # Vent-Sweep controls
        self.sweep_chk = QCheckBox("Enable Vent-Cutoff Sweep (kPa list):")
        self.sweep_chk.setChecked(True)
        self.sweep_chk.toggled.connect(self._on_sweep_toggled)

        self.sweep_edit = QLineEdit("0.040, 0.250, 0.600, 1.200")
        self.sweep_edit.setToolTip(
            "Comma-separated vent-cutoff pressures (kPa). Higher cutoffs close the vent valve earlier "
            "(shorter vent duration T_vent) to extrapolate T_vent -> 0 non-circularly."
        )
        self.sweep_edit.textChanged.connect(self._update_run_button_label)

        p_grid.addWidget(QLabel("Target Pressure:"), 0, 0)
        p_grid.addWidget(self.target_spin, 0, 1)
        p_grid.addWidget(QLabel("Equilibration Hold:"), 1, 0)
        p_grid.addWidget(self.hold_spin, 1, 1)
        p_grid.addWidget(QLabel("Single Vent Cutoff:"), 2, 0)
        p_grid.addWidget(self.vent_tol_spin, 2, 1)
        p_grid.addWidget(QLabel("Recovery Duration:"), 3, 0)
        p_grid.addWidget(self.rec_spin, 3, 1)
        p_grid.addWidget(QLabel("Sample Rate:"), 4, 0)
        p_grid.addWidget(self.hz_spin, 4, 1)
        p_grid.addWidget(QLabel("Repeats per Point:"), 5, 0)
        p_grid.addWidget(self.num_runs_spin, 5, 1)
        p_grid.addWidget(QLabel("Inter-Run Rest:"), 6, 0)
        p_grid.addWidget(self.rest_spin, 6, 1)
        p_grid.addWidget(self.sweep_chk, 7, 0)
        p_grid.addWidget(self.sweep_edit, 7, 1)
        left_layout.addWidget(param_group)

        # 3. Action Buttons
        btn_layout = QHBoxLayout()
        self.run_btn = QPushButton("Start Vent Sweep")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 8px; background-color: #2e7d32; color: white;")
        self.run_btn.clicked.connect(self.start_batch)

        self.stop_btn = QPushButton("Abort / Vent")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("font-weight: bold; padding: 8px; background-color: #c62828; color: white;")
        self.stop_btn.clicked.connect(self.abort_run)

        btn_layout.addWidget(self.run_btn)
        btn_layout.addWidget(self.stop_btn)
        left_layout.addLayout(btn_layout)

        # 4. Multi-Run Ensemble Table
        ens_group = QGroupBox("Ensemble & Vent-Sweep Results (Leak-Calibrated + Blowdown-Corrected)")
        ens_layout = QVBoxLayout(ens_group)

        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels([
            "Run", "vent_ms", "k_leak (10⁻³)", "p1", "p2", "p3_cal", "tau_th", "F", "gamma_app", "gamma_cal"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self.on_table_select)
        ens_layout.addWidget(self.table)

        self.ensemble_label = QLabel("Ensemble Mean: — (Run at least 1 cycle)")
        self.ensemble_label.setStyleSheet("font-weight: bold; font-size: 12px; padding: 4px;")
        self.ensemble_label.setWordWrap(True)
        ens_layout.addWidget(self.ensemble_label)

        tbl_btns = QHBoxLayout()
        self.del_btn = QPushButton("Remove Selected")
        self.del_btn.clicked.connect(self.remove_selected_run)
        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self.clear_all_runs)
        self.export_btn = QPushButton("Export CSVs...")
        self.export_btn.clicked.connect(self.export_results)
        tbl_btns.addWidget(self.del_btn)
        tbl_btns.addWidget(self.clear_btn)
        tbl_btns.addWidget(self.export_btn)
        ens_layout.addLayout(tbl_btns)

        left_layout.addWidget(ens_group)
        splitter.addWidget(left_panel)

        # --- RIGHT PANEL ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        self.canvas = MplCanvas(self)
        right_layout.addWidget(self.canvas)
        splitter.addWidget(right_panel)

        splitter.setSizes([610, 770])

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._on_sweep_toggled(self.sweep_chk.isChecked())
        self.status_bar.showMessage("Ready. 30s Hold / 20s Recovery + Vent Sweep configured.")

    def _on_sweep_toggled(self, checked):
        self.sweep_edit.setEnabled(checked)
        self.vent_tol_spin.setEnabled(not checked)
        self._update_run_button_label()

    def _parse_sweep_cutoffs(self):
        parts = [p.strip() for p in self.sweep_edit.text().split(",") if p.strip()]
        vals = [float(p) for p in parts]
        if not vals:
            raise ValueError("Enter at least one comma-separated vent cutoff pressure (kPa).")
        for v in vals:
            if not (0.005 <= v < self.target_spin.value() - 0.5):
                raise ValueError(f"Vent cutoff {v} kPa must be between 0.005 kPa and target pressure - 0.5 kPa.")
        return vals

    def _update_run_button_label(self, *_):
        repeats = self.num_runs_spin.value()
        if self.sweep_chk.isChecked():
            try:
                pts = len(self._parse_sweep_cutoffs())
                total = pts * repeats
                self.run_btn.setText(f"Start Vent Sweep ({pts} pts × {repeats} = {total} Runs)")
            except Exception:
                self.run_btn.setText("Start Vent Sweep")
        else:
            if repeats == 1:
                self.run_btn.setText("Start Single Run")
            else:
                self.run_btn.setText(f"Start Sequence ({repeats} Runs)")

    def refresh_ports(self):
        self.port_combo.clear()
        ports = list(serial.tools.list_ports.comports())
        default_idx = 0
        for i, p in enumerate(ports):
            self.port_combo.addItem(f"{p.device} — {p.description}", p.device)
            if "COM16" in p.device or "ACM" in p.device or "USB" in p.description.upper():
                default_idx = i
        if ports:
            self.port_combo.setCurrentIndex(default_idx)

    def start_batch(self):
        port = self.port_combo.currentData()
        if not port:
            QMessageBox.warning(self, "No Port", "No serial port selected.")
            return

        repeats = self.num_runs_spin.value()
        self.run_queue = []
        if self.sweep_chk.isChecked():
            try:
                cutoffs = self._parse_sweep_cutoffs()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Sweep List", str(exc))
                return
            for c in cutoffs:
                for rep in range(1, repeats + 1):
                    self.run_queue.append({
                        "vent_tol": c,
                        "label": f"cutoff={c:.3f} kPa (rep {rep}/{repeats})"
                    })
        else:
            c = self.vent_tol_spin.value()
            for rep in range(1, repeats + 1):
                self.run_queue.append({
                    "vent_tol": c,
                    "label": f"cutoff={c:.3f} kPa (run {rep}/{repeats})"
                })

        self.batch_total = len(self.run_queue)
        self.batch_completed = 0
        self.batch_active = True

        self.run_btn.setEnabled(False)
        self.num_runs_spin.setEnabled(False)
        self.sweep_chk.setEnabled(False)
        self.sweep_edit.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self._launch_single_cycle()

    def _launch_single_cycle(self):
        if not self.batch_active or not self.run_queue:
            return

        item = self.run_queue.pop(0)
        vent_tol = item["vent_tol"]
        port = self.port_combo.currentData()
        cmd = (
            f"RUN {self.target_spin.value():.2f} "
            f"{self.hold_spin.value():.1f} "
            f"{vent_tol:.3f} "
            f"{self.rec_spin.value():.1f} "
            f"{self.hz_spin.value()}"
        )

        self.live_t = []
        self.live_p = []
        self.canvas.ax_full.clear()
        self.canvas.ax_rec.clear()
        run_tag = f"Run {self.batch_completed + 1}/{self.batch_total} [{item['label']}]"
        self.canvas.ax_full.set_title(f"Live Acquisition — {run_tag}...")
        self.canvas.ax_full.set_ylabel("Gauge Pressure (kPa)")
        self.canvas.ax_full.grid(True, alpha=0.3)
        self.canvas.draw()

        self.status_bar.showMessage(f"{run_tag} on {port}: {cmd}")

        self.worker = SerialWorker(port, 115200, cmd)
        self.worker.sample_received.connect(self.on_live_sample)
        self.worker.info_received.connect(
            lambda msg, tag=run_tag: self.status_bar.showMessage(f"{tag} | {msg}")
        )
        self.worker.cycle_finished.connect(
            lambda rows, meta, vt=vent_tol: self.on_cycle_finished(rows, meta, vt)
        )
        self.worker.error_occurred.connect(self.on_worker_error)
        self.worker.start()

    def _restore_controls(self):
        self.batch_active = False
        self.run_btn.setEnabled(True)
        self.num_runs_spin.setEnabled(True)
        self.sweep_chk.setEnabled(True)
        self._on_sweep_toggled(self.sweep_chk.isChecked())
        self.stop_btn.setEnabled(False)

    def abort_run(self):
        self.batch_active = False
        self.rest_timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.request_abort()
        self._restore_controls()
        self.status_bar.showMessage("Run sequence aborted by user.")

    def on_worker_error(self, err_msg):
        self.rest_timer.stop()
        self._restore_controls()
        self.status_bar.showMessage(f"Error: {err_msg}")
        QMessageBox.critical(self, "Serial Communication Error", err_msg)

    def on_live_sample(self, t_s, phase, raw, kpa):
        self.live_t.append(t_s)
        self.live_p.append(kpa)
        if len(self.live_t) % 4 == 0:
            run_tag = f"Run {self.batch_completed + 1}/{self.batch_total}"
            self.canvas.ax_full.clear()
            self.canvas.ax_full.plot(self.live_t, self.live_p, "b-", linewidth=1.3)
            self.canvas.ax_full.set_title(f"Live Cycle [{run_tag}] ({phase}) — P = {kpa:.3f} kPa")
            self.canvas.ax_full.set_ylabel("Gauge Pressure (kPa)")
            self.canvas.ax_full.grid(True, alpha=0.3)
            self.canvas.draw_idle()

    def on_cycle_finished(self, rows, meta, vent_tol):
        try:
            result = self.analyze_run(rows, meta, vent_tol)
        except Exception as exc:
            self._restore_controls()
            QMessageBox.warning(self, "Fit Error", f"Could not fit run data:\n{exc}")
            return

        self.runs.append(result)
        self.append_table_row(result)
        self.update_ensemble_stats()
        self.plot_run(result)

        self.batch_completed += 1
        if self.batch_active and self.run_queue:
            rest_s = self.rest_spin.value()
            if rest_s > 0.0:
                self.rest_remaining_s = rest_s
                self.rest_timer.start()
            else:
                self._launch_single_cycle()
        else:
            self._restore_controls()
            self.status_bar.showMessage(
                f"Completed {self.batch_completed} run(s). Latest: "
                f"vent={result['vent_ms']} ms, k_leak={result['k_leak']*1000:.2f}e-3 s^-1, "
                f"gamma_cal={result['gamma_cal']:.4f}"
            )

    def _on_rest_tick(self):
        if not self.batch_active:
            self.rest_timer.stop()
            return
        self.rest_remaining_s -= 0.2
        if self.rest_remaining_s <= 0.0:
            self.rest_timer.stop()
            self._launch_single_cycle()
        else:
            self.status_bar.showMessage(
                f"Completed {self.batch_completed}/{self.batch_total} runs. "
                f"Thermal rest before Run #{self.batch_completed + 1}: "
                f"{self.rest_remaining_s:.1f} s remaining..."
            )

    def analyze_run(self, rows, meta, vent_tol):
        times = np.array([r[0] for r in rows])
        phases = [r[1] for r in rows]
        p_kpa = np.array([r[3] for r in rows])

        # 1. Pre-vent equilibrated pressure p1 & in-situ leak constant k_leak from HOLD_P1
        hold_mask = np.array([ph == "HOLD_P1" for ph in phases])
        t_hold = times[hold_mask]
        p_hold = p_kpa[hold_mask]

        tail_mask = t_hold >= (t_hold[-1] - 2.0)
        p1 = float(np.mean(p_hold[tail_mask]))
        p1_std = float(np.std(p_hold[tail_mask]))

        # Extract k_leak from the equilibrated second half of HOLD_P1 (t_rel >= 0.5 * duration)
        t_hold_rel = t_hold - t_hold[0]
        hold_dur = float(t_hold_rel[-1])
        eq_mask = (t_hold_rel >= max(14.0, 0.5 * hold_dur)) & (p_hold > 0.2)
        if np.sum(eq_mask) >= 10:
            slope_ln = float(np.polyfit(t_hold_rel[eq_mask], np.log(p_hold[eq_mask]), 1)[0])
            k_leak = max(0.0, -slope_ln)
        else:
            k_leak = 0.0

        # 2. Venting phase timestamps & pressures
        vent_mask = np.array([ph == "VENT" for ph in phases])
        t_vent = times[vent_mask]
        p_vent = p_kpa[vent_mask]

        rec_mask = np.array([ph == "RECOVERY" for ph in phases])
        t_rec_abs = times[rec_mask]
        p_rec = p_kpa[rec_mask]

        t_open = float(t_hold[-1]) if len(t_hold) > 0 else float(t_vent[0])
        t_close = float(t_vent[-1]) if len(t_vent) > 0 else float(t_rec_abs[0])
        t_rec = t_rec_abs - t_close

        vent_ms = meta.get("vent_ms", int(round((t_close - t_open) * 1000)))
        t_vent_dur = max(0.01, vent_ms / 1000.0)

        # 3. Fit valve blowdown time constant tau_v during VENT
        if len(t_vent) >= 2:
            dt_v = np.concatenate(([0.0], t_vent - t_open))
            pv_fit = np.concatenate(([p1], p_vent))
            valid_v = dt_v >= 0.0
            dt_v = dt_v[valid_v]
            pv_fit = pv_fit[valid_v]
            try:
                popt_v, _ = curve_fit(
                    lambda dt, tv: p1 * np.exp(-dt / tv),
                    dt_v,
                    pv_fit,
                    p0=[max(t_vent_dur / 4.5, 0.03)],
                    bounds=(1e-3, 10.0),
                )
                tau_v = float(popt_v[0])
            except Exception:
                tau_v = t_vent_dur / 4.5
        else:
            tau_v = t_vent_dur / 4.5

        # 4. Deconvolve RECOVERY trace for mass leakage: Q(t) = P_rec(t) * exp(+k_leak * t)
        q_rec = p_rec * np.exp(k_leak * t_rec)
        p0 = [float(np.max(q_rec)), max(0.05, float(np.max(q_rec) - q_rec[0])), 3.5]
        bounds = ([-1.0, 0.0, 0.05], [20.0, 20.0, 60.0])
        popt, pcov = curve_fit(recovery_exp_model, t_rec, q_rec, p0=p0, bounds=bounds)
        p3_cal, dp_cal, tau_th = [float(v) for v in popt]
        perr = np.sqrt(np.diag(pcov))

        p2_cal = p3_cal - dp_cal
        gamma_app = (p1 - p2_cal) / max(1e-6, p1 - p3_cal)

        # 5. Finite-blowdown retention factor F
        if abs(tau_v - tau_th) < 1e-4:
            F = float((t_vent_dur / tau_th) * np.exp(-t_vent_dur / tau_th))
        else:
            F = float(
                (np.exp(-t_vent_dur / tau_th) - np.exp(-t_vent_dur / tau_v))
                / (1.0 - tau_v / tau_th)
            )
        F = max(0.10, min(1.0, F))

        denom_corr = max(1e-6, p1 * F - (p3_cal - p2_cal))
        gamma_cal = float((p1 * F) / denom_corr)

        dp2_err = float(np.sqrt(perr[0]**2 + perr[1]**2))
        dgamma_app = float(gamma_app * np.sqrt(
            (p1_std / max(1e-6, p1))**2 +
            ((p1_std + dp2_err) / max(1e-6, (p1 - p3_cal)))**2
        ))
        dgamma_cal = float(dgamma_app * (gamma_cal / max(1e-6, gamma_app)))

        return {
            "run_id": len(self.runs) + 1,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "vent_tol": vent_tol,
            "rows": rows,
            "times": times,
            "p_kpa": p_kpa,
            "t_rec": t_rec,
            "p_rec": p_rec,
            "q_rec": q_rec,
            "popt": popt,
            "k_leak": k_leak,
            "p1": p1,
            "p2": p2_cal,
            "p3": p3_cal,
            "tau_v": tau_v,
            "tau_th": tau_th,
            "vent_ms": vent_ms,
            "F": F,
            "gamma_app": gamma_app,
            "dgamma_app": dgamma_app,
            "gamma_cal": gamma_cal,
            "dgamma_cal": dgamma_cal,
        }

    def append_table_row(self, res):
        r = self.table.rowCount()
        self.table.insertRow(r)
        vals = [
            f"#{res['run_id']}",
            f"{res['vent_ms']}",
            f"{res['k_leak']*1000:.2f}",
            f"{res['p1']:.3f}",
            f"{res['p2']:.3f}",
            f"{res['p3']:.3f}",
            f"{res['tau_th']:.2f}",
            f"{res['F']:.4f}",
            f"{res['gamma_app']:.4f}",
            f"{res['gamma_cal']:.4f}",
        ]
        for c, text in enumerate(vals):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, c, item)
        self.table.selectRow(r)

    def on_table_select(self):
        selected = self.table.selectionModel().selectedRows()
        if selected:
            idx = selected[0].row()
            if 0 <= idx < len(self.runs):
                self.plot_run(self.runs[idx])

    def remove_selected_run(self):
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            return
        idx = selected[0].row()
        self.runs.pop(idx)
        self.table.removeRow(idx)
        self.update_ensemble_stats()

    def clear_all_runs(self):
        self.runs.clear()
        self.table.setRowCount(0)
        self.update_ensemble_stats()

    def update_ensemble_stats(self):
        if not self.runs:
            self.ensemble_label.setText("Ensemble Mean: — (No runs)")
            return
        g_app = np.array([r["gamma_app"] for r in self.runs])
        g_cal = np.array([r["gamma_cal"] for r in self.runs])
        t_vents = np.array([r["vent_ms"] / 1000.0 for r in self.runs])

        mean_app = float(np.mean(g_app))
        mean_cal = float(np.mean(g_cal))

        extrap_str = ""
        if len(self.runs) >= 3 and (np.max(t_vents) - np.min(t_vents)) > 0.15:
            # Linear extrapolation of gamma_app(T_vent -> 0)
            slope, intercept = np.polyfit(t_vents, g_app, 1)
            extrap_str = f"   |   T_vent->0 Extrap γ_app(0) = {intercept:.4f}"

        if len(g_cal) > 1:
            sem_app = float(np.std(g_app, ddof=1) / np.sqrt(len(g_app)))
            sem_cal = float(np.std(g_cal, ddof=1) / np.sqrt(len(g_cal)))
            self.ensemble_label.setText(
                f"Ensemble (N={len(g_cal)}):  "
                f"γ_app = {mean_app:.4f} ± {sem_app:.4f}   |   "
                f"γ_cal (F + k_leak) = {mean_cal:.4f} ± {sem_cal:.4f}"
                f"{extrap_str}"
            )
        else:
            r0 = self.runs[0]
            self.ensemble_label.setText(
                f"Single Run (N=1):  "
                f"γ_app = {mean_app:.4f} ± {r0['dgamma_app']:.4f}   |   "
                f"γ_cal (F + k_leak) = {mean_cal:.4f} ± {r0['dgamma_cal']:.4f}"
            )

    def plot_run(self, res):
        ax1 = self.canvas.ax_full
        ax2 = self.canvas.ax_rec
        ax1.clear()
        ax2.clear()

        ax1.plot(res["times"], res["p_kpa"], "k.-", markersize=3, linewidth=1.0, label="Measured Gauge Pressure")
        ax1.axhline(res["p1"], color="tab:blue", linestyle="--", label=f"p1 = {res['p1']:.3f} kPa")
        ax1.axhline(res["p3"], color="tab:green", linestyle="--", label=f"p3_cal = {res['p3']:.3f} kPa")
        ax1.axhline(res["p2"], color="tab:red", linestyle=":", label=f"p2 = {res['p2']:.3f} kPa")
        ax1.set_title(
            f"Run #{res['run_id']}  |  k_leak = {res['k_leak']*1000:.2f}×10⁻³ s⁻¹, F = {res['F']:.4f}  →  "
            f"γ_cal = {res['gamma_cal']:.4f} ± {res['dgamma_cal']:.4f}"
        )
        ax1.set_ylabel("Gauge Pressure (kPa)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)

        t_dense = np.linspace(0, res["t_rec"][-1], 300)
        ax2.plot(res["t_rec"], res["p_rec"], "o", color="gray", markersize=3, alpha=0.6, label="Raw Recovery P(t)")
        ax2.plot(res["t_rec"], res["q_rec"], "ko", markersize=3.5, label="Leak-Deconvolved Q(t) = P(t)·exp(+k·t)")
        ax2.plot(
            t_dense,
            recovery_exp_model(t_dense, *res["popt"]),
            "r-",
            linewidth=2.0,
            label=(
                f"Fit: Q(t) = {res['p3']:.3f} - {res['p3']-res['p2']:.3f} exp(-t / {res['tau_th']:.2f}s)  "
                f"[vent = {res['vent_ms']} ms]"
            )
        )
        ax2.set_title("Leak-Compensated Isochoric Thermal Recovery")
        ax2.set_xlabel("Time Since Vent Closure (s)")
        ax2.set_ylabel("Gauge Pressure (kPa)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="lower right", fontsize=8)

        self.canvas.draw()

    def export_results(self):
        if not self.runs:
            QMessageBox.information(self, "Nothing to Export", "Run at least one cycle first.")
            return

        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Save Run CSVs")
        if not folder:
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = f"{folder}/clement_desormes_summary_{stamp}.csv"
        with open(summary_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "run_id", "timestamp", "vent_tol_kpa", "k_leak_s_inv",
                "p1_kpa", "p2_kpa", "p3_cal_kpa",
                "tau_v_s", "tau_th_s", "vent_ms", "F",
                "gamma_app", "dgamma_app", "gamma_cal", "dgamma_cal"
            ])
            for r in self.runs:
                w.writerow([
                    r["run_id"], r["timestamp"], f"{r['vent_tol']:.4f}", f"{r['k_leak']:.6f}",
                    f"{r['p1']:.5f}", f"{r['p2']:.5f}", f"{r['p3']:.5f}",
                    f"{r['tau_v']:.4f}", f"{r['tau_th']:.4f}", r["vent_ms"],
                    f"{r['F']:.5f}",
                    f"{r['gamma_app']:.5f}", f"{r['dgamma_app']:.5f}",
                    f"{r['gamma_cal']:.5f}", f"{r['dgamma_cal']:.5f}",
                ])

        for r in self.runs:
            raw_path = f"{folder}/clement_desormes_run{r['run_id']}_{stamp}.csv"
            with open(raw_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_s", "phase", "raw_adc", "p_gauge_kpa"])
                w.writerows(r["rows"])

        self.status_bar.showMessage(f"Exported summary + {len(self.runs)} raw CSV files to {folder}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ClementDesormesWindow()
    win.show()
    sys.exit(app.exec())