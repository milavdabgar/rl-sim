"""Host side of the cart-pole rig: CartPoleServer.ino's protocol, the sim's observation built from its state, and a
50 Hz policy loop.

  venv/bin/python -m deploy.cartpole_fw.host check --port /dev/ttyUSB0          # live state, for the power-on checks
  venv/bin/python -m deploy.cartpole_fw.host run --port /dev/ttyUSB0 \\
      --policy runs/cartpole_rig/CP003_rail/best_model/best_model.zip --seconds 10 --log run1.csv

The observation is rlsim/cartpole_rig_env.py's, term for term: [x / x_soft, sin(theta), cos(theta), xdot, thetadot,
last 3 actions], theta = 0 upright. The firmware reports the pole angle since the tare (pole hanging = 0) in its
own sign; POLE_SIGN maps it to the sim's hinge (README, power-on check 3).
"""
import argparse
import csv
import math
import struct
import time

import numpy as np

from rlsim.cartpole_rig_env import MAX_ACCEL, CONTROL_DT, track_geometry

CMD_READY, CMD_GET_STATE, CMD_SET_ACCEL, CMD_ENGAGE, CMD_DISENGAGE, CMD_TARE, CMD_HOME = 1, 2, 3, 4, 5, 6, 9
NAK = 0xEE
STATE = struct.Struct("<IffffB")
POLE_SIGN = +1.0                    # sim hinge: tip pushed toward +x (the cart's + direction) reads negative


class Rig:
    def __init__(self, port, baud=2_000_000):
        if hasattr(port, "write"):
            self.ser = port
        else:
            import serial
            self.ser = serial.Serial(port, baud, timeout=0.5)
            time.sleep(2.0)                                  # the Nano resets when the port opens
        self._cmd(CMD_READY, expect=CMD_READY)

    def _cmd(self, c, payload=b"", expect=None, timeout=0.5):
        self.ser.write(bytes([c]) + payload)
        if expect is None:
            return
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            b = self.ser.read(1)
            if b:
                if b[0] == NAK:
                    raise RuntimeError(f"firmware refused command {c} (switch pressed, or a fault)")
                if b[0] == expect:
                    return
        raise TimeoutError(f"no ack for command {c}")

    def state(self):
        self.ser.write(bytes([CMD_GET_STATE]))
        raw = self.ser.read(STATE.size)
        if len(raw) != STATE.size:
            raise TimeoutError("short state")
        t, x, pole, xdot, pole_vel, f = STATE.unpack(raw)
        return dict(t=t * 1e-6, x=x, pole=pole, xdot=xdot, pole_vel=pole_vel, engaged=bool(f & 1),
                    fault=bool(f & 6), homed=bool(f & 8), braking=bool(f & 16))

    def accel(self, a):
        self.ser.write(bytes([CMD_SET_ACCEL]) + struct.pack("<f", a))

    def tare(self):
        self._cmd(CMD_TARE, expect=CMD_TARE)

    def engage(self):
        self._cmd(CMD_ENGAGE)

    def disengage(self):
        self._cmd(CMD_DISENGAGE)

    def home(self, timeout=30.0):
        self._cmd(CMD_HOME, expect=CMD_HOME, timeout=timeout)


class ObsBuilder:
    def __init__(self, track="rail", act_hist=3):
        self.x_soft = track_geometry(track)[2]
        self.hist = [0.0] * act_hist

    def __call__(self, s):
        th = (POLE_SIGN * s["pole"] - math.pi + math.pi) % (2 * math.pi) - math.pi
        return np.array([s["x"] / self.x_soft, math.sin(th), math.cos(th), s["xdot"], POLE_SIGN * s["pole_vel"],
                         *self.hist])

    def push(self, a):
        if self.hist:
            self.hist = [a] + self.hist[:-1]


def wait_still(rig, still_s=2.0, max_vel=0.05, timeout=60.0, clock=time.monotonic, sleep=time.sleep):
    """Wait until the pole has hung still (|pole_vel| < max_vel rad/s) for still_s. The tare must be taken at rest:
    no policy holds a pole with a 0.05 rad zero error (a 2.9 deg offset needs a steady 0.5 m/s^2 of cart
    acceleration, which runs out of rail in about a second, and the policy has no integral state to learn it; CP004
    trained on +-0.05 rad and still fails every such episode). At rest, the 608 bearing's friction leaves under
    0.001 rad."""
    t0 = t_still = clock()
    while clock() - t0 < timeout:
        if abs(rig.state()["pole_vel"]) > max_vel:
            t_still = clock()
        elif clock() - t_still >= still_s:
            return
        sleep(0.02)
    raise TimeoutError("pole never settled: steady it by hand and retry")


def run(rig, policy, seconds, track="rail", act_hist=3, log=None, clock=time.monotonic, sleep=time.sleep):
    """Swing-up from hanging: wait for the pole to hang still, tare, engage, home, then the policy at 50 Hz. Returns
    the log rows."""
    obs_b = ObsBuilder(track, act_hist)
    wait_still(rig, clock=clock, sleep=sleep)
    rig.tare()
    rig.engage()
    rig.home()
    rows = []
    t_next = clock()
    try:
        for k in range(int(seconds / CONTROL_DT)):
            s = rig.state()
            if s["fault"] or not s["engaged"]:
                raise RuntimeError(f"rig stopped: {s}")
            obs = obs_b(s)
            a = float(np.clip(policy(obs), -1, 1))
            rig.accel(a * MAX_ACCEL)
            obs_b.push(a)
            rows.append(dict(k=k, a=a, **s))
            t_next += CONTROL_DT
            sleep(max(0.0, t_next - clock()))
    finally:
        rig.accel(0.0)                                       # then the firmware's host timeout brakes it to rest
        sleep(0.5)
        rig.disengage()
        if log and rows:
            with open(log, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run"])
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--policy", default="")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--track", default="rail")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    rig = Rig(a.port)
    if a.mode == "check":
        rig.tare()
        print("tared: pole should hang at rest. Ctrl-C to stop.")
        obs_b = ObsBuilder(a.track)
        while True:
            s = rig.state()
            o = obs_b(s)
            print(f"\rx {1000 * s['x']:7.1f} mm  pole {math.degrees(s['pole']):7.1f} deg  theta(sim) "
                  f"{math.degrees(math.atan2(o[1], o[2])):7.1f} deg  flags e{s['engaged']:d} f{s['fault']:d} "
                  f"h{s['homed']:d}", end="", flush=True)
            time.sleep(0.05)
    from stable_baselines3 import SAC
    model = SAC.load(a.policy, device="cpu")
    rows = run(rig, lambda o: model.predict(o, deterministic=True)[0][0], a.seconds, a.track, log=a.log or None)
    up = [abs(((POLE_SIGN * r["pole"]) % (2 * math.pi)) - math.pi) < math.radians(12) for r in rows]
    print(f"{len(rows)} steps, upright {100 * np.mean(up):.0f}% of the time, last 3 s all upright: {all(up[-150:])}")


if __name__ == "__main__":
    main()
