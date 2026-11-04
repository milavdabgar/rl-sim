"""Evaluate a 5" quad checkpoint deterministically and export it to ONNX.

  venv-isaac/bin/python -m rlsim.quad5.eval runs/quad5/Q001/model_1499.pt [--export results/policies/quad5_Q001]

Scenarios (1024 envs x 10 s each):
  nominal    no randomization; random tilted, moving start; hold one goal
  dr         full training randomization incl. wind, kicks and goal steps every ~5 s
  worst      dr plus the hard corner: 50 ms latency, 20% less thrust, rate loop 2x slower, 15% heavier, old obs
  lat75      dr with 75 ms latency, outside the training range (how much margin is there?); any latNN works
Reports crash %, median/95th percentile position error over the last 5 s and median yaw error.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import torch

from .env import PHYS_DT, POLICY_DT, Quad5Env, yaw_of
from .params import INT_CLAMP, INT_LEAK, DRRanges, QuadParams
from .train import TRAIN_CFG


def load_policy(ckpt, device="cuda:0"):
    """Returns (policy, integral_obs); the input width in the checkpoint says whether the integral is used. The run's
    quad5_cfg.json (integral leak and clamp) rides along as policy.quad5_cfg."""
    import torch as _t
    from rsl_rl.runners import OnPolicyRunner
    sd = _t.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    integral = sd["actor.0.weight"].shape[1] > 18
    env = Quad5Env(8, device, integral_obs=integral)
    runner = OnPolicyRunner(env, copy.deepcopy(TRAIN_CFG), None, device=device)   # the runner pops nested keys
    runner.load(ckpt, load_optimizer=False)
    pol = runner.alg.policy.eval()
    cfg_path = Path(ckpt).parent / "quad5_cfg.json"
    pol.quad5_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return pol, integral


@torch.no_grad()
def run(policy, scenario, n=1024, device="cuda:0", seconds=10.0, integral=False):
    dr = DRRanges()
    fig8 = scenario.startswith("fig8")                  # fig8_P: dr, the goal flies a figure-8 (1.2 x 0.6 m) of period P s
    ff = scenario.startswith("fig8ff")
    if fig8:                                            # two laps in one episode
        period = float(scenario.split("_")[1]) if "_" in scenario else 10.0
        seconds = max(seconds, 2 * period)
    env = Quad5Env(n, device, randomize=scenario != "nominal", dr=dr, seed=123, integral_obs=integral,
                   episode_s=max(10.0, seconds + 1))
    qc = getattr(policy, "quad5_cfg", {})
    env.int_leak, env.int_clamp = qc.get("int_leak", INT_LEAK), qc.get("int_clamp", INT_CLAMP)
    if scenario == "nominal":
        env.goal_step_s = math.inf
    if scenario == "worst":
        env.fixed = {"delay": round(0.050 / PHYS_DT), "thrust_scale": 0.8, "rate_tau": QuadParams().rate_tau * 2.0,
                     "mass": QuadParams().mass * 1.15, "obs_delayed": True}
    if scenario.startswith("mocap"):                   # mocap / mocap2: dr + the real-mocap effects at 1x / 2x
        env.mocap_real = float(scenario[5:] or 1)
    if scenario.startswith("lat"):                     # latNN: dr with a fixed NN ms latency
        d = round(int(scenario[3:]) / 1000 / PHYS_DT)
        env.max_delay = max(env.max_delay, d + 1)
        env.act_buf = torch.zeros(n, env.max_delay + 1, 4, device=device)
        env.act_buf[..., 0] = QuadParams().hover_thrust
        env.fixed = {"delay": d}
    if fig8:
        env.goal_step_s = math.inf
    env.reset()
    if hasattr(policy, "bind"):                         # the PID baseline reads the goal yaw and episode starts
        policy.bind(env)
    centre = env.goal.clone()
    steps = int(seconds / POLICY_DT)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    errs, yaws = [], []
    for t in range(steps):
        if fig8:                                        # starts at the centre; peak goal speed 5.3 / period m/s
            w0 = 2 * math.pi / period
            w = w0 * t * POLICY_DT
            cy, sy = torch.cos(env.goal_yaw), torch.sin(env.goal_yaw)
            z = torch.zeros_like(cy)
            rot = lambda x, y: torch.stack([x * cy - y * sy, x * sy + y * cy, z], -1)
            env.goal = centre + rot(0.6 * math.sin(w), 0.3 * math.sin(2 * w))
            if ff:                                      # fig8ff_P: the policy is told the goal's velocity
                env.goal_vel = rot(0.6 * w0 * math.cos(w) + z, 0.6 * w0 * math.cos(2 * w) + z)
        obs = env.get_observations()
        a = policy.act_inference(obs)
        _, _, done, ex = env.step(a)
        crashed = done.bool() & ~ex["time_outs"]
        alive &= ~crashed
        if t >= steps // 2:
            errs.append(torch.where(alive, (env.pos - env.goal).norm(dim=-1), torch.nan))
            ye = torch.atan2(torch.sin(yaw_of(env.quat) - env.goal_yaw), torch.cos(yaw_of(env.quat) - env.goal_yaw))
            yaws.append(torch.where(alive, ye.abs(), torch.nan))
    e = torch.stack(errs).flatten()
    e = e[~e.isnan()]
    y = torch.stack(yaws).flatten()
    y = y[~y.isnan()]
    return {"crash_pct": round(100 * (1 - alive.float().mean().item()), 2),
            "pos_err_med_cm": round(100 * e.median().item(), 1) if len(e) else None,
            "pos_err_p95_cm": round(100 * e.quantile(0.95).item(), 1) if len(e) else None,
            "yaw_err_med_deg": round(math.degrees(y.median().item()), 1) if len(y) else None}


class _Exportable(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.norm, self.actor = policy.actor_obs_normalizer, policy.actor

    def forward(self, obs):
        return self.actor(self.norm(obs)).clamp(-1, 1)


def export(policy, out, integral=False):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m = _Exportable(policy).cpu().eval()
    torch.onnx.export(m, torch.zeros(1, policy.actor[0].in_features), str(out.with_suffix(".onnx")), input_names=["obs"],
                      output_names=["action"], opset_version=17, dynamo=False)
    p = QuadParams()
    qc = getattr(policy, "quad5_cfg", {})
    leak, clamp = qc.get("int_leak", INT_LEAK), qc.get("int_clamp", INT_CLAMP)
    meta = {"obs": ["pos_err_goal_frame(3)", "vel_goal_frame(3)", "gravity_body(3)", "sin_yaw_err", "cos_yaw_err",
                    "body_rate/max_rate(3)", "last_action(4)"]
            + ([f"pos_err_integral_goal_frame(3): i = clip(i * {leak} + 0.02 * pos_err, +-{clamp})"]
               if integral else []),
            "int_leak": leak, "int_clamp": clamp,
            "action": {"thrust_N": f"{p.hover_thrust:.4f} * (1 + 1.5 a0), clip [0, {p.max_thrust_hover_ratio} hover]",
                       "rates_rad_s": list(p.max_rate), "order": "thrust, roll, pitch, yaw rate (body FLU)"},
            "policy_dt": POLICY_DT, "nominal": p.__dict__}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    policy.to("cuda:0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--export", default="")
    ap.add_argument("--scenarios", default="nominal,dr,worst,lat75")
    a = ap.parse_args()
    pol, integral = load_policy(a.ckpt)
    res = {s: run(pol, s, integral=integral) for s in a.scenarios.split(",")}
    for s, r in res.items():
        print(f"{s:8s} {r}")
    if a.export:
        export(pol, a.export, integral)
        print("exported", a.export + ".onnx")


if __name__ == "__main__":
    main()
