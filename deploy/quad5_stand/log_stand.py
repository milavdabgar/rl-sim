"""Thrust/latency stand logger for the 5" quad: the whole quad bolted to a load cell, flown through Betaflight exactly
as the policy flies it (MSP override of the throttle channel, acro, airmode), so the measured curve includes
throttle_limit, the mixer, the ESC and the props.

Three streams, each timestamped on arrival with the same monotonic clock:
  cmd.csv   every throttle change: send time, throttle (us), phase (sweep / step)
  fc.csv    MSP_MOTOR_TELEMETRY + MSP_ANALOG at --rate Hz: request and reply times, 4 x rpm (bidirectional DShot),
            invalid-frame fraction, vbat
  lc.csv    HX711 samples from the Nano (hx711_stream.ino) at 80 Hz: arrival time, raw counts
plus tare.csv (load cell with the motors stopped, before and after) and meta.json.

Run it on the Pi over the flight UART, so the step test's dead time includes the same path the policy uses.
See README.md for the stand, the Betaflight settings and the safety steps.

  venv/bin/python -m deploy.quad5_stand.log_stand calib --lc /dev/ttyUSB0 --grams 500        # once per stand
  venv/bin/python -m deploy.quad5_stand.log_stand run --fc /dev/serial0 --lc /dev/ttyUSB0 --out stand_runs/run1
"""
import argparse
import csv
import json
import os
import threading
import time

import numpy as np

from deploy.quad5_runtime import msp

SWEEP_US = list(range(1000, 2001, 50))       # static sweep levels, up then down
SWEEP_HOLD_S = 2.5
STEP_PAIRS, STEP_HOLD_S = 20, 0.4


def schedule(step_lo=1500, step_hi=1750):
    """[(duration s, throttle us, phase)]: idle, static sweep up and down, then throttle steps around hover."""
    s = [(2.0, 1000, "idle")]
    s += [(SWEEP_HOLD_S, us, "sweep") for us in SWEEP_US + SWEEP_US[::-1][1:]]
    s += [(1.0, step_lo, "step")]
    for _ in range(STEP_PAIRS):
        s += [(STEP_HOLD_S, step_hi, "step"), (STEP_HOLD_S, step_lo, "step")]
    s += [(1.0, 1000, "idle")]
    return s


class LoadCell(threading.Thread):
    """Reads 'raw\\n' lines from the Nano; stamps each on arrival (HX711 at 80 Hz, so +-6 ms; only used for statics)."""

    def __init__(self, port, baud=115200):
        super().__init__(daemon=True)
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.samples, self.lock = [], threading.Lock()
        time.sleep(2.0)                          # the Nano resets when the port opens
        self.ser.reset_input_buffer()

    def run(self):
        while True:
            line = self.ser.readline().strip()
            t = time.monotonic()
            try:
                raw = int(line)
            except ValueError:
                continue
            with self.lock:
                self.samples.append((t, raw))

    def take(self):
        with self.lock:
            out, self.samples = self.samples, []
        return out

    def mean(self, seconds):
        self.take()
        time.sleep(seconds)
        return float(np.mean([r for _, r in self.take()]))


class Fc:
    def __init__(self, port, baud=921600):
        if port.startswith("tcp://"):
            import socket
            host, p = port[6:].split(":")
            self.io = socket.create_connection((host, int(p)))
            self.io.setblocking(False)
            self.read = self._sock_read
            self.write = self.io.sendall
        else:
            import serial
            self.io = serial.Serial(port, baud, timeout=0)
            self.read = lambda: self.io.read(1024)
            self.write = self.io.write
        self.parser = msp.Parser()

    def _sock_read(self):
        try:
            return self.io.recv(1024)
        except BlockingIOError:
            return b""

    def throttle(self, us):
        self.write(msp.set_raw_rc([1500, 1500, us, 1500]))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(a):
    lc = LoadCell(a.lc)
    lc.start()
    fc = Fc(a.fc)
    os.makedirs(a.out, exist_ok=True)
    sched = schedule(a.step_lo, a.step_hi)
    total = sum(d for d, _, _ in sched)
    input(f"Quad bolted to the stand, props on, area clear, motors DISARMED. Enter to tare (3 s)... ")
    tare = [(time.monotonic() + 1.5, lc.mean(3.0))]
    input(f"Arm with the radio (throttle low), flip MSP override on, step back. The test runs {total:.0f} s, "
          f"max throttle 2000 us. Flip override off or disarm to stop. Enter to start... ")
    cmd_rows, fc_rows, lc_rows = [], [], []
    pending = {msp.MSP_MOTOR_TELEMETRY: [], msp.MSP_ANALOG: []}
    vbat, dt = 0.0, 1.0 / a.rate
    t0 = time.monotonic()
    t_next, seg_end, k = t0, t0, -1
    us = 1000
    try:
        while True:
            now = time.monotonic()
            if now >= seg_end:
                k += 1
                if k == len(sched):
                    break
                dur, us, phase = sched[k]
                seg_end += dur
                fc.throttle(us)
                cmd_rows.append((time.monotonic(), us, phase))
            else:
                fc.throttle(us)                  # keep the override fresh (Betaflight drops stale MSP RC)
            t_req = time.monotonic()
            fc.write(msp.encode(msp.MSP_MOTOR_TELEMETRY) + msp.encode(msp.MSP_ANALOG))
            pending[msp.MSP_MOTOR_TELEMETRY].append(t_req)
            pending[msp.MSP_ANALOG].append(t_req)
            for cmd, payload, ok in fc.parser.feed(fc.read()):
                if cmd not in pending or not pending[cmd]:
                    continue
                tq = pending[cmd].pop(0)             # MSP replies come back in request order
                if not ok:
                    continue
                if cmd == msp.MSP_ANALOG:
                    vbat = msp.decode_analog(payload)
                else:
                    rpm, bad = msp.decode_motor_telemetry(payload)
                    fc_rows.append((tq, time.monotonic(), *rpm[:4], max(bad[:4]), vbat))
            lc_rows += lc.take()
            # armed above idle with no rpm (dshot_bidir off reads as 0 rpm, 0 % invalid) or mostly bad frames
            if sched[k][2] == "sweep" and fc_rows and (fc_rows[-1][-2] > 0.5 or max(fc_rows[-1][2:6]) == 0):
                raise RuntimeError("no DShot telemetry: check dshot_bidir = ON and motor_poles")
            t_next += dt
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        print("stopped early")
    finally:
        for _ in range(20):
            fc.throttle(1000)
            time.sleep(0.01)
    input("Disarm now and flip override off. Enter to re-tare (3 s)... ")
    tare.append((time.monotonic() + 1.5, lc.mean(3.0)))
    write_csv(os.path.join(a.out, "cmd.csv"), ["t", "throttle_us", "phase"], cmd_rows)
    write_csv(os.path.join(a.out, "fc.csv"), ["t_req", "t_rx", "rpm1", "rpm2", "rpm3", "rpm4", "invalid", "vbat"], fc_rows)
    write_csv(os.path.join(a.out, "lc.csv"), ["t", "raw"], lc_rows)
    write_csv(os.path.join(a.out, "tare.csv"), ["t", "raw"], tare)
    cal = json.load(open(a.calib))
    json.dump({"counts_per_n": cal["counts_per_n"], "step_lo": a.step_lo, "step_hi": a.step_hi, "rate_hz": a.rate,
               "mass_kg": a.mass, "note": a.note}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {a.out}: {len(fc_rows)} telemetry rows, {len(lc_rows)} load-cell samples; "
          f"next: venv/bin/python -m deploy.quad5_stand.fit_stand {a.out}")


def calib(a):
    lc = LoadCell(a.lc)
    lc.start()
    input("Stand empty (or with the quad on it, motors off). Enter to zero... ")
    z = lc.mean(3.0)
    input(f"Put the {a.grams:g} g reference weight on the thrust axis, pressing the way the weight presses. Enter... ")
    w = lc.mean(3.0)
    cpn = (w - z) / (a.grams / 1000 * 9.80665)
    json.dump({"counts_per_n": cpn, "grams": a.grams}, open(a.calib, "w"), indent=1)
    print(f"{cpn:.1f} counts per newton (weight direction) -> {a.calib}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "run"])
    ap.add_argument("--lc", default="/dev/ttyUSB0", help="the Nano's serial port")
    ap.add_argument("--fc", default="/dev/serial0", help="flight-controller UART, or tcp://127.0.0.1:5761")
    ap.add_argument("--calib", default="loadcell.json")
    ap.add_argument("--grams", type=float, default=500)
    ap.add_argument("--out", default="stand_runs/run1")
    ap.add_argument("--rate", type=float, default=200, help="telemetry poll rate, Hz")
    ap.add_argument("--step-lo", type=int, default=1500)
    ap.add_argument("--step-hi", type=int, default=1750)
    ap.add_argument("--mass", type=float, default=None, help="all-up flying mass on a kitchen scale, kg")
    ap.add_argument("--note", default="", help="battery, props, temperature...")
    a = ap.parse_args()
    calib(a) if a.cmd == "calib" else run(a)


if __name__ == "__main__":
    main()
