import machine
import time
import sys
import select

# ==============================================================================
# Waveshare RP2040-Zero: Minimalist USB Serial Acquisition Firmware (main.py)
# Pinout:
#   GP14 -> HX710B DOUT (OUT)
#   GP15 -> HX710B PD_SCK (SCK)
#   GP2  -> RFP30N06LE #1 Gate (5V 370 Air Pump)
#   GP3  -> RFP30N06LE #2 Gate (12V Exhaust Vent Solenoid)
#   GP4  -> RFP30N06LE #3 Gate (12V Pump-Isolation Solenoid)
# ==============================================================================
DOUT_PIN      = 15
SCK_PIN       = 14
PUMP_PIN      = 2
VENT_PIN      = 3
ISO_VALVE_PIN = 4

COUNTS_PER_KPA = 203000.0
VALVE_LEAD_MS  = 150
MAX_PUMP_S     = 10.0
MIN_VENT_MS    = 100
MAX_VENT_S     = 2.0

pump      = machine.Pin(PUMP_PIN, machine.Pin.OUT, value=0)
vent      = machine.Pin(VENT_PIN, machine.Pin.OUT, value=0)
iso_valve = machine.Pin(ISO_VALVE_PIN, machine.Pin.OUT, value=0)

class HX710B:
    def __init__(self, dout_pin, sck_pin):
        self.dout = machine.Pin(dout_pin, machine.Pin.IN)
        self.sck = machine.Pin(sck_pin, machine.Pin.OUT, value=0)
        self.sck.value(1)
        time.sleep_us(80)
        self.sck.value(0)
        time.sleep_ms(50)

    def read_raw(self, timeout_ms=500):
        t0 = time.ticks_ms()
        while self.dout.value() == 1:
            if time.ticks_diff(time.ticks_ms(), t0) > timeout_ms:
                raise RuntimeError("HX710B timeout")
        val = 0
        irq = machine.disable_irq()
        try:
            for _ in range(24):
                self.sck.value(1)
                time.sleep_us(1)
                val = (val << 1) | self.dout.value()
                self.sck.value(0)
                time.sleep_us(1)
            # 27 pulses total -> Differential input @ 40 Hz
            for _ in range(3):
                self.sck.value(1)
                time.sleep_us(1)
                self.sck.value(0)
                time.sleep_us(1)
        finally:
            machine.enable_irq(irq)
        if val & 0x800000:
            val -= 0x1000000
        return val

sensor = HX710B(DOUT_PIN, SCK_PIN)

def safe_all_off():
    pump.value(0)
    vent.value(0)
    iso_valve.value(0)

def check_abort():
    if select.select([sys.stdin], [], [], 0)[0]:
        cmd = sys.stdin.readline().strip().upper()
        if cmd == "STOP":
            return True
    return False

def tare_with_open_vent(n=40):
    vent.value(1)
    time.sleep_ms(600)
    for _ in range(5):
        sensor.read_raw()
    vals = []
    while len(vals) < n:
        r = sensor.read_raw()
        if -8388000 < r < 8388000:
            vals.append(r)
    off = sum(vals) / float(len(vals))
    sensor.read_raw()
    vent.value(0)
    time.sleep_ms(150)
    return off

def log_sample(t0_ms, offset, phase, delay_ms=0):
    raw = sensor.read_raw()
    t_ms = time.ticks_diff(time.ticks_ms(), t0_ms)
    kpa = (raw - offset) / COUNTS_PER_KPA
    valid = (-8388000 < raw < 8388000) and (-5.0 <= kpa <= 18.5)
    if valid:
        print(f"DATA,{t_ms},{phase},{raw},{kpa:.4f}")
    if delay_ms > 0:
        time.sleep_ms(delay_ms)
    return t_ms, kpa, valid

def run_cycle(target_kpa=8.5, hold_s=15.0, vent_tol_kpa=0.04, rec_s=20.0, sample_hz=20):
    safe_all_off()
    delay_ms = max(0, int(1000.0 / max(1, sample_hz)) - 25)
    try:
        offset = tare_with_open_vent(40)
        t0 = time.ticks_ms()
        print(f"INFO,TARE_OK,{offset:.1f}")

        # 1. Dynamic Pump to target_kpa (full 40 Hz polling)
        iso_valve.value(1)
        time.sleep_ms(VALVE_LEAD_MS)
        pump.value(1)

        t_pump_start = time.ticks_ms()
        above_count = 0
        while True:
            if check_abort():
                print("INFO,ABORTED")
                return
            _, kpa, valid = log_sample(t0, offset, "PUMP", 0)
            elapsed_ms = time.ticks_diff(time.ticks_ms(), t_pump_start)
            if valid and kpa >= target_kpa and elapsed_ms > 150:
                above_count += 1
                if above_count >= 2:
                    break
            else:
                above_count = 0
            if elapsed_ms > int(MAX_PUMP_S * 1000):
                print("WARN,MAX_PUMP_TIMEOUT")
                break

        pump.value(0)
        iso_valve.value(0)

        # 2. Equilibration Hold (P1)
        t_hold_start = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t_hold_start) < int(hold_s * 1000):
            if check_abort():
                print("INFO,ABORTED")
                return
            log_sample(t0, offset, "HOLD_P1", delay_ms)

        # 3. Dynamic Zero-Crossing Exhaust Vent (full 40 Hz polling)
        vent.value(1)
        t_vent_start = time.ticks_ms()
        while True:
            _, kpa, valid = log_sample(t0, offset, "VENT", 0)
            elapsed_ms = time.ticks_diff(time.ticks_ms(), t_vent_start)
            if valid and elapsed_ms >= MIN_VENT_MS and kpa <= vent_tol_kpa:
                break
            if elapsed_ms > int(MAX_VENT_S * 1000):
                print("WARN,MAX_VENT_TIMEOUT")
                break
        vent.value(0)
        vent_dur_ms = time.ticks_diff(time.ticks_ms(), t_vent_start)
        print(f"INFO,VENT_CLOSED_MS,{vent_dur_ms}")

        # 4. Isochoric Thermal Recovery
        t_rec_start = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t_rec_start) < int(rec_s * 1000):
            if check_abort():
                print("INFO,ABORTED")
                return
            log_sample(t0, offset, "RECOVERY", delay_ms)

        print("INFO,CYCLE_DONE")
    finally:
        safe_all_off()

safe_all_off()
print("READY,RP2040_CLEMENT_DESORMES")

while True:
    if select.select([sys.stdin], [], [], 0.05)[0]:
        line = sys.stdin.readline().strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].upper()
        if cmd == "PING":
            print("PONG")
        elif cmd == "STOP":
            safe_all_off()
            print("INFO,STOPPED")
        elif cmd == "RUN":
            tkpa  = float(parts[1]) if len(parts) > 1 else 8.5
            hs    = float(parts[2]) if len(parts) > 2 else 15.0
            vtol  = float(parts[3]) if len(parts) > 3 else 0.04
            recs  = float(parts[4]) if len(parts) > 4 else 20.0
            shz   = int(parts[5])   if len(parts) > 5 else 20
            run_cycle(tkpa, hs, vtol, recs, shz)
