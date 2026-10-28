"""Cascaded PID baseline in the same sim and through the same interface as the policies, for the latency comparison.

The structure is PX4's multicopter position controller, ending where the policy ends (collective thrust + body rates
to Betaflight's rate loop):
    position P -> velocity setpoint (clipped)  ->  velocity PID -> acceleration  ->  thrust vector m (a + g)
    -> collective thrust = thrust vector . body z,  desired attitude = thrust direction (tilt-limited) + goal yaw
    -> attitude P, tilt first then yaw (PX4's reduced attitude) -> body-rate command (clipped to the policy's max rates)
It sees the policy's observation (noisy, possibly one step old, in the goal frame): the attitude comes from the
gravity vector and the yaw error, and the mass it compensates is the nominal one. Unlike the policy it keeps PX4's
own integrator: a non-leaky integral of the velocity error with an anti-windup clamp, held in the world frame
(it reads the goal yaw, which the real system knows because it sends the goal) and cleared at each episode start.
The policy's leaky, clamped integral input cannot trim out the randomized wind and thrust error (31 cm median
error with it), so this is the stronger and fairer baseline.

  venv-isaac/bin/python -m rlsim.quad5.pid_baseline --tune              # gain search on the randomized scenario
  venv-isaac/bin/python -m rlsim.quad5.pid_baseline --tune --tune-on dr,worst --gains results/quad5_pid_gains_robust.json
  venv-isaac/bin/python -m rlsim.quad5.pid_baseline --compare runs/quad5/Q003/model_1499.pt
"""
import argparse
import itertools
import json
import math
from dataclasses import asdict, dataclass

import torch

from .env import POLICY_DT
from .eval import load_policy, run
from .params import G, QuadParams


@dataclass
class PidGains:
    kp_pos: tuple = (1.0, 1.0, 1.5)         # 1/s, position error -> velocity setpoint
    v_max: tuple = (1.5, 1.5, 1.0)          # m/s
    kp_vel: tuple = (2.5, 2.5, 4.0)         # 1/s, velocity error -> acceleration
    ki: tuple = (1.0, 1.0, 2.0)             # 1/s, integral of the velocity error -> acceleration
    i_max: float = 4.0                      # m/s^2, anti-windup clamp on the integral's acceleration
    kd_vel: tuple = (0.0, 0.0, 0.0)         # s^-0, acceleration from the velocity error's rate (noisy; 0 = PI)
    tilt_max_deg: float = 35.0
    kp_att: tuple = (7.0, 7.0, 3.0)         # 1/s, rotation error -> body rate


class CascadedPid:
    """Duck-types the rsl_rl policy (act_inference) on Quad5Env observations."""

    def __init__(self, gains: PidGains, n, device="cuda:0", p: QuadParams | None = None):
        self.g, self.p, self.dev = gains, p or QuadParams(), device
        t = lambda v: torch.tensor(v, device=device, dtype=torch.float32)
        self.kp_pos, self.v_max, self.kp_vel, self.ki, self.kd = (t(gains.kp_pos), t(gains.v_max), t(gains.kp_vel),
                                                                  t(gains.ki), t(gains.kd_vel))
        self.kp_att, self.max_rate = t(gains.kp_att), t(self.p.max_rate)
        self.prev_verr = torch.zeros(n, 3, device=device)
        self.i_acc = torch.zeros(n, 3, device=device)               # world frame, m/s^2
        self.env = None

    def bind(self, env):
        self.env = env

    def act_inference(self, obs_td):
        o = obs_td["policy"]
        e, v, g_b = o[:, 0:3], o[:, 3:6], o[:, 6:9]                 # goal frame: pos - goal, velocity; body gravity
        sin_y, cos_y = o[:, 9], o[:, 10]
        # outer loops, in the goal frame (a yaw rotation of the world, so z is up)
        v_sp = torch.maximum(torch.minimum(-self.kp_pos * e, self.v_max), -self.v_max)
        v_err = v_sp - v
        new = (self.env.episode_length_buf == 0)[:, None]
        self.prev_verr = torch.where(new, v_err, self.prev_verr)
        self.i_acc = torch.where(new, 0.0, self.i_acc)
        cy, sy = torch.cos(self.env.goal_yaw), torch.sin(self.env.goal_yaw)
        to_w = lambda u: torch.stack([cy * u[:, 0] - sy * u[:, 1], sy * u[:, 0] + cy * u[:, 1], u[:, 2]], -1)
        to_g = lambda u: torch.stack([cy * u[:, 0] + sy * u[:, 1], -sy * u[:, 0] + cy * u[:, 1], u[:, 2]], -1)
        self.i_acc = (self.i_acc + POLICY_DT * self.ki * to_w(v_err)).clamp(-self.g.i_max, self.g.i_max)
        acc = self.kp_vel * v_err + to_g(self.i_acc) + self.kd * (v_err - self.prev_verr) / POLICY_DT
        self.prev_verr = v_err
        f = acc + torch.tensor([0.0, 0, G], device=self.dev)       # per unit mass
        f[:, 2] = f[:, 2].clamp(min=0.2 * G)
        tilt_max = math.radians(self.g.tilt_max_deg)                # limit the tilt, keep the vertical part
        horiz = f[:, :2].norm(dim=-1).clamp(min=1e-6)
        h_max = f[:, 2] * math.tan(tilt_max)
        f[:, :2] *= (h_max / horiz).clamp(max=1.0)[:, None]
        # current attitude (body -> goal frame) from the body gravity vector and the yaw error, ZYX
        th = torch.asin(g_b[:, 0].clamp(-1, 1))
        ph = torch.atan2(-g_b[:, 1], -g_b[:, 2])
        R = zyx(torch.atan2(sin_y, cos_y), th, ph)
        z_b = R[:, :, 2]
        thrust = self.p.mass * (f * z_b).sum(-1)                    # PX4: project onto the current body z
        # attitude, PX4-style with tilt before yaw: tilt the body z onto the thrust direction (shortest rotation,
        # in the body frame), and turn toward the goal heading separately, so a large yaw error never tips the quad
        zd = (R.transpose(1, 2) @ (f / f.norm(dim=-1, keepdim=True))[:, :, None])[:, :, 0]
        axis = torch.stack([-zd[:, 1], zd[:, 0]], -1)                # e_z x z_d, |.| = sin(tilt error)
        sin_t = axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        tilt_err = torch.atan2(sin_t, zd[:, 2:3])
        w_xy = self.kp_att[:2] * axis * tilt_err / sin_t
        w_z = -self.kp_att[2] * torch.atan2(sin_y, cos_y)
        w = torch.cat([w_xy, w_z[:, None]], -1).clamp(-self.max_rate, self.max_rate)
        a0 = (thrust / self.p.hover_thrust - 1) / 1.5
        return torch.cat([a0[:, None], w / self.max_rate], -1).clamp(-1, 1)

def zyx(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    return torch.stack([
        torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        torch.stack([-sp, cp * sr, cp * cr], -1)], -2)


def evaluate(gains, scenarios, n=1024):
    return {s: run(CascadedPid(gains, n), s, n=n) for s in scenarios}


def score(r):
    """Crashes dominate; then the median and tail error (cm)."""
    return 10 * r["crash_pct"] + (r["pos_err_med_cm"] or 99) + 0.3 * (r["pos_err_p95_cm"] or 99)


def tune(on=("dr",), n=1024):
    """Coordinate search, summed score over the scenarios `on`: each gain group scaled around its current value,
    3 passes."""
    total = lambda gains: sum(score(r) for r in evaluate(gains, on, n).values())
    g = PidGains()
    best = total(g)
    print(f"  start: score {best:.2f}")
    groups = {"kp_pos": [0.6, 0.8, 1.25, 1.6], "kp_vel": [0.6, 0.8, 1.25, 1.6], "ki": [0.0, 0.5, 2.0],
              "kp_att": [0.6, 0.8, 1.25, 1.6], "kd_vel": [0.0, 0.03, 0.08], "v_max": [0.7, 1.4]}
    for _ in range(3):
        for name, scales in groups.items():
            base = getattr(g, name)
            for s in scales:
                val = (s, s, s) if name == "kd_vel" else tuple(x * s for x in base)
                cand = PidGains(**{**asdict(g), name: val})
                sc = total(cand)
                if sc < best - 1e-3:
                    best, g = sc, cand
                    print(f"  {name} -> {tuple(round(x, 3) for x in val)}: score {sc:.2f}")
    return g, best


LAT_MS = [10, 25, 50, 75, 100, 125]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-on", default="dr", help="scenarios the gain search scores, e.g. dr,worst")
    ap.add_argument("--gains", default="results/quad5_pid_gains.json")
    ap.add_argument("--compare", default="", help="policy checkpoint for the latency sweep")
    ap.add_argument("--out", default="results/quad5_pid_vs_policy.json")
    a = ap.parse_args()
    if a.tune:
        g, sc = tune(a.tune_on.split(","))
        json.dump(asdict(g), open(a.gains, "w"), indent=1)
        print(f"tuned gains (score {sc:.2f}) -> {a.gains}: {asdict(g)}")
    g = PidGains(**{k: tuple(v) if isinstance(v, list) else v for k, v in json.load(open(a.gains)).items()})
    scen = ["nominal", "dr", "worst"] + [f"lat{m}" for m in LAT_MS]
    res = {"pid": evaluate(g, scen)}
    if a.compare:
        pol, integral = load_policy(a.compare)
        res["policy"] = {s: run(pol, s, integral=integral) for s in scen}
    for name, r in res.items():
        print(name)
        for s, v in r.items():
            print(f"  {s:8s} crash {v['crash_pct']:5.1f}%  err med {v['pos_err_med_cm']} cm  p95 {v['pos_err_p95_cm']} cm  "
                  f"yaw {v['yaw_err_med_deg']} deg")
    json.dump({"gains": asdict(g), "policy": a.compare, **res}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
