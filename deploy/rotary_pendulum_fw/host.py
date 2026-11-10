"""Run the rotary pendulum policy on the rig: LowLevelServer firmware over USB serial, 50 Hz loop on the PC.

The deployable policy is the 8M world-model SAC (RESEARCH-GOAL.md, 2026-07-30: latency-on mean 0.663, worst corner
0.592). Its observation is the rig's 5 numbers plus the world model's GRU state, which carries the commands still in
flight (the sim randomizes 0-40 ms of action delay). The GRU is updated with (obs_t, a_t) after each action, exactly
as `WorldModelBeliefWrapper` did in training.

  venv/bin/python -m deploy.rotary_pendulum_fw.host check --port /dev/ttyUSB0     # live state, nothing moves
  venv/bin/python -m deploy.rotary_pendulum_fw.host run --port /dev/ttyUSB0 --seconds 10 --log run1.csv
"""
import argparse
import csv
import math
import time

import numpy as np

from rlsim.rotary_pendulum_real_interface import CMD_TARE_PENDULUM, RealControlInterface

CONTROL_DT = 0.02
POLICY = "results/policies/rotary_pendulum_WM8M.zip"
# Fine-tuned 2026-11-03 for a 3-12 g tip disc plus mass/damping/gear DR (same world model). Use it when the weighed
# pendulum is outside WM8M's band (tip_mass_check --measured): see planning/BUILD_PLAN_DRONE_PENDULUM.md.
POLICY_TIP = "results/policies/rotary_pendulum_WM8M_tip.zip"
# Fine-tune 5 of the tip policy (2026-11-08, runs/sac_rotarypendulum_tipmass_physicsdr_1794124803): only for a disc
# heavier than 11 g (12 g 80%, 13 g 80% vs WM8M_tip 85 / 35%); otherwise WM8M_tip is as good or better.
POLICY_TIP_HEAVY = "results/policies/rotary_pendulum_WM8M_tip_heavy.zip"
WORLD_MODEL = "results/policies/rotary_pendulum_WM8M_worldmodel.pt"
ARM_ABORT_RAD = math.radians(120)    # the firmware brakes at 125 deg on its own; stop the run just before


class BeliefPolicy:
    def __init__(self, policy=POLICY, world_model=WORLD_MODEL):
        import torch
        from stable_baselines3 import SAC

        from rlsim.diag_rotary_pendulum_worldmodel import _load_world_model
        self.torch = torch
        self.model = SAC.load(policy, device="cpu")
        self.wm, ckpt = _load_world_model(world_model)
        self.hidden = ckpt["hidden_size"]
        self.reset()

    def reset(self):
        self.h = self.torch.zeros(1, 1, self.hidden)

    def __call__(self, obs):
        torch = self.torch
        aug = np.concatenate([obs, self.h.view(-1).numpy()]).astype(np.float32)
        a = float(np.clip(self.model.predict(aug, deterministic=True)[0][0], -1, 1))
        with torch.no_grad():
            o = self.wm.normalize_obs(torch.from_numpy(np.asarray(obs, np.float32)).view(1, 1, -1))
            _, self.h = self.wm.gru(torch.cat([o, torch.tensor([[[a]]])], dim=-1), self.h)
        return a


def tare(iface):
    """Re-zero the pendulum encoder: only with the pendulum hanging at rest (see wait_still)."""
    with iface._lock:
        iface._ser.write(bytes([CMD_TARE_PENDULUM]))
        iface._ser.flush()
        if iface._ser.read(1) != bytes([CMD_TARE_PENDULUM]):
            raise RuntimeError("no reply to TARE")


def wait_still(iface, still_s=2.0, max_vel=0.05, timeout=60.0, clock=time.monotonic, sleep=time.sleep):
    """Wait until the pendulum has hung still for still_s: a tare taken while it swings leaves a zero error that
    no memoryless policy can hold upright against (cart-pole CP004, same rule in deploy/cartpole_fw/host.py)."""
    t0 = t_still = clock()
    while clock() - t0 < timeout:
        if abs(iface.read_sensors()[4]) > max_vel:
            t_still = clock()
        elif clock() - t_still >= still_s:
            return
        sleep(0.02)
    raise TimeoutError("pendulum never settled: steady it by hand and retry")


def run(iface, policy, seconds, log=None, clock=time.monotonic, sleep=time.sleep):
    """Swing-up from hanging: wait for rest, tare, then the policy at 50 Hz. Returns the log rows."""
    wait_still(iface, clock=clock, sleep=sleep)
    tare(iface)
    policy.reset()
    rows = []
    t_next = clock()
    try:
        for k in range(int(seconds / CONTROL_DT)):
            obs = iface.read_sensors()
            if abs(obs[0]) > ARM_ABORT_RAD:
                raise RuntimeError(f"arm at {math.degrees(obs[0]):.0f} deg: stopping")
            a = policy(obs)
            iface.write_actuators(np.array([a]))
            rows.append(dict(k=k, t=clock(), a=a, arm=obs[0], theta=math.atan2(obs[1], obs[2]), arm_vel=obs[3],
                             pen_vel=obs[4]))
            t_next += CONTROL_DT
            sleep(max(0.0, t_next - clock()))
    finally:
        iface.write_actuators(np.array([0.0]))
        iface.emergency_stop()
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
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--log", default="")
    ap.add_argument("--policy", default=POLICY, help=f"SAC zip; {POLICY_TIP} for an off-nominal tip mass")
    a = ap.parse_args()
    iface = RealControlInterface(a.port).open()   # open() engages the motor
    try:
        if a.mode == "check":
            iface.emergency_stop()                    # disengaged: turn the arm and pendulum by hand
            tare(iface)
            print("tared: the pendulum should hang at rest (theta -180). Ctrl-C to stop.")
            while True:
                o = iface.read_sensors()
                print(f"\rarm {math.degrees(o[0]):7.1f} deg  theta {math.degrees(math.atan2(o[1], o[2])):7.1f} deg  "
                      f"arm_vel {o[3]:6.2f}  pen_vel {o[4]:6.2f} rad/s", end="", flush=True)
                time.sleep(0.05)
        t0 = time.perf_counter()
        rows = run(iface, BeliefPolicy(policy=a.policy), a.seconds, log=a.log or None)
        up = [abs(r["theta"]) < math.radians(15) for r in rows]
        late = [r["t"] for r in rows]
        print(f"{len(rows)} steps in {time.perf_counter() - t0:.1f} s (loop period {1000 * np.median(np.diff(late)):.1f} ms), "
              f"upright {100 * np.mean(up):.0f}% of the time, last 3 s all upright: {all(up[-150:])}")
    finally:
        iface.close()


if __name__ == "__main__":
    main()
