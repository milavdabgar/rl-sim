"""Fly a quad5 policy: mocap + gyro in, MSP RC channels out to Betaflight, at 50 Hz.

Procedure on the robot (see README): the pilot arms and takes off by hand in acro, brings the quad to ~1 m inside
the net, then flips the MSP-override switch. The runtime holds the pose it had at that moment, then follows goals
sent over UDP ("goto x y z yaw_deg" to port 9871). Flipping the switch back gives the radio full control again.

  venv/bin/python -m deploy.quad5_runtime.run_quad results/policies/quad5_Q001 --sim --seconds 20
  python -m deploy.quad5_runtime.run_quad results/policies/quad5_Q001 --port /dev/serial0      # on the Pi
  python -m deploy.quad5_runtime.run_quad auto --stand stand_runs/run1/stand_fit.json      # policy by measured latency
"""
import argparse
import json
import math
import socket
import time

import numpy as np
import onnxruntime as ort

from rlsim.quad5.obs_np import ObsBuilder, quat_to_R
from rlsim.quad5.params import INT_CLAMP, INT_LEAK, QuadParams

from .mapping import FcConfig, action_to_channels, thrust_to_throttle
from .safety import Limits, Safety

DT = 0.02

# Policy by measured total latency (stand dead time + mocap), from the seed checks in planning/DRONE_TESTBEDS_PLAN.md:
# each one is used up to a few ms below the top of its trained range, since the measurement has its own spread.
POLICY_BY_LATENCY = [(0.045, "results/policies/quad5_Q003"),   # trained 10-50 ms: most precise (dr 5.0 cm)
                     (0.070, "results/policies/quad5_Q021"),   # Q015 + 5 cm fine-tune: 4.8 cm dr, 0.1% crashes at 75 ms (Q003 3-13%)
                     (0.095, "results/policies/quad5_Q005"),   # trained 10-100 ms: 0.1% crashes at 100 ms
                     (0.120, "results/policies/quad5_Q027")]   # Q019 + 5 cm fine-tune: 0.7% crashes at 125 ms (Q005 4.3%)


def pick_policy(latency_s):
    for top, path in POLICY_BY_LATENCY:
        if latency_s <= top:
            return path
    raise SystemExit(f"measured latency {1000 * latency_s:.0f} ms is beyond every trained policy: cut it or retrain")


class QuadRuntime:
    def __init__(self, policy_path, backend, cfg: FcConfig, limits: Limits | None = None):
        meta = json.loads(open(policy_path + ".json").read())
        self.p = QuadParams(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["nominal"].items()})
        if not np.allclose(cfg.max_rate_rad_s, self.p.max_rate, rtol=0.02):
            raise ValueError(f"Betaflight max rates {cfg.max_rate_rad_s} differ from the policy's {self.p.max_rate}")
        self.sess = ort.InferenceSession(policy_path + ".onnx", providers=["CPUExecutionProvider"])
        self.ob = ObsBuilder(self.p.max_rate, integral=self.sess.get_inputs()[0].shape[1] > 18,
                             leak=meta.get("int_leak", INT_LEAK), clamp=meta.get("int_clamp", INT_CLAMP))
        self.be, self.cfg, self.safety = backend, cfg, Safety(limits)
        self.goal, self.goal_yaw, self.engaged = None, 0.0, False
        self.late = 0

    def engage(self, pos, quat):
        """Hold the current pose: called on the tick the override switch is seen on, so the goal is where the pilot
        handed over, not where the program started. A fresh Safety: flipping the switch off and on is the pilot's
        decision to try again after a fault."""
        R = quat_to_R(quat)
        self.goal, self.goal_yaw = np.array(pos, float), math.atan2(R[1, 0], R[0, 0])
        self.ob.reset()
        self.safety = Safety(self.safety.lim)
        self.engaged = True

    def set_goal(self, xyz, yaw):
        lim = self.safety.lim
        self.goal = np.clip(np.asarray(xyz, float), np.array(lim.box_min) + 0.3, np.array(lim.box_max) - 0.3)
        self.goal_yaw = yaw

    def tick(self):
        s = self.be.read()
        if s is None:
            return None
        pos, vel, quat, age, gyro, vbat = s
        if not self.be.override or vbat <= 0:
            # The pilot is flying (override off), or no battery reading yet. Keep sending centred sticks at hover
            # throttle: Betaflight applies the last MSP values for the tick or two before we see the switch flip.
            self.engaged = False
            self.be.send([1500, 1500, thrust_to_throttle(self.p.hover_thrust, max(vbat, self.cfg.v_ref), self.cfg),
                          1500, *self.cfg.aux])
            return {"idle": "override off" if self.be.override is False else "no battery reading yet"}
        if not self.engaged:
            self.engage(pos, quat)
            print(f"override on: holding {np.round(pos, 2).tolist()}")
        fault = self.safety.check(pos, vel, quat, age, vbat)
        if fault:
            thr = thrust_to_throttle(0.85 * self.p.hover_thrust, vbat, self.cfg)
            self.be.send([1500, 1500, thr, 1500, *self.cfg.aux])
            return {"fault": fault}
        obs = self.ob.build(pos, vel, quat, gyro, self.goal, self.goal_yaw)
        a = np.clip(self.sess.run(None, {"obs": obs[None]})[0][0], -1, 1)
        ch, thrust, rates = action_to_channels(a, self.p.hover_thrust, self.p.max_thrust_hover_ratio, vbat, self.cfg)
        self.be.send(ch)
        self.ob.set_action(a)
        return {"pos": pos, "err": float(np.linalg.norm(np.asarray(pos) - self.goal)), "thrust": thrust,
                "channels": ch}

    def run(self, seconds, goal_port=None, script=None, log_every=1.0):
        sock = None
        if goal_port:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("0.0.0.0", goal_port))
            sock.setblocking(False)
        t0, k, out = time.monotonic(), 0, None
        while k * DT < seconds:
            t_tick = time.monotonic()
            if script:
                for t_s, xyz, yaw in script:
                    if abs(k * DT - t_s) < DT / 2:
                        self.set_goal(xyz, math.radians(yaw))
            if sock:
                try:
                    msg = sock.recv(128).decode().split()
                    if msg and msg[0] == "goto":
                        self.set_goal([float(v) for v in msg[1:4]], math.radians(float(msg[4])))
                except (BlockingIOError, ValueError, IndexError):
                    pass
            out = self.tick()
            if out and "fault" in out:
                print(f"[{k * DT:6.2f}s] FAULT: {out['fault']}")
                if not self.be.realtime:
                    break
            elif out and "idle" in out:
                if k % int(log_every / DT) == 0:
                    print(f"[{k * DT:6.2f}s] waiting: {out['idle']}")
            elif out and k % int(log_every / DT) == 0:
                print(f"[{k * DT:6.2f}s] pos {np.round(out['pos'], 3).tolist()} goal {np.round(self.goal, 2).tolist()}"
                      f" err {100 * out['err']:.1f} cm thrust {out['thrust']:.2f} N thr {out['channels'][2]:.0f} us")
            if self.be.realtime:
                spent = time.monotonic() - t_tick
                self.late = self.late + 1 if spent > DT else 0
                if self.late >= 5:
                    self.safety.fault = "5 late ticks in a row"
                self.be.advance(DT - spent)
            else:
                self.be.advance(DT)
            k += 1
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="exported policy path without extension, or 'auto' (needs --stand)")
    ap.add_argument("--sim", action="store_true", help="closed loop against the MuJoCo plant (no hardware)")
    ap.add_argument("--port", default="/dev/serial0", help="UART, or tcp://127.0.0.1:5761 for Betaflight SITL")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--stand", default=None, help="stand_fit.json from deploy/quad5_stand (required on hardware)")
    a = ap.parse_args()
    if a.policy == "auto":
        if not a.stand:
            raise SystemExit("policy 'auto' picks by the stand's measured latency: pass --stand stand_fit.json")
        latency = json.load(open(a.stand))["latency"]
        a.policy = pick_policy(latency)
        print(f"measured latency {1000 * latency:.0f} ms -> {a.policy}")
    if a.stand:
        cfg = FcConfig.from_stand(a.stand)
    elif a.sim or a.port.startswith("tcp://"):
        cfg = FcConfig()
    else:
        raise SystemExit("--stand stand_fit.json is required on hardware: the placeholder thrust curve is a guess")
    if a.sim:
        from .backends import SimBackend
        rt = QuadRuntime(a.policy, SimBackend(cfg, start=(0, 0, 1.0)), cfg)
        script = [(4.0, (0.5, 0.0, 1.0), 0), (8.0, (0.5, 0.5, 1.4), 45), (12.0, (-0.5, 0.0, 0.8), -30),
                  (16.0, (0.0, 0.0, 1.0), 0)]
        rt.run(a.seconds, script=script)
    else:
        from .backends import HardwareBackend
        rt = QuadRuntime(a.policy, HardwareBackend(cfg, a.port), cfg)
        rt.run(a.seconds, goal_port=9871)


if __name__ == "__main__":
    main()
