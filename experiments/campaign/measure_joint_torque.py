"""Replay a trained biped policy and measure per-joint torque demand (Desi-Lite motor sizing).

For each joint: RMS, p95, p99 and max of |computed torque| (the PD controller's demand before the
actuator limit), and the fraction of steps pinned at the limit (|applied| >= 98% of the limit).
Sizing rule of thumb: continuous motor rating >= RMS, peak rating >= p99; a joint pinned at its limit
more than a few % of the time is torque-starved.

Note: for Isaac Lab's implicit actuators these are Isaac Lab's own estimates of the PD torque from
the current joint state (PhysX solves the drive implicitly), which is the standard way to read them.

Usage (5.1 stack):
  REGISTER_MODULE=bhl_register venv-isaac/bin/python measure_joint_torque.py \
      --task Velocity-Berkeley-Humanoid-Lite-Biped-v0 --checkpoint <model.pt> --out <file.json>
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--num_envs", type=int, default=256)
ap.add_argument("--steps", type=int, default=1500)
AppLauncher.add_app_launcher_args(ap)
args, _ = ap.parse_known_args()
args.headless = True
app = AppLauncher(args).app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
__import__(os.environ.get("REGISTER_MODULE", "bhl_register")).register()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
robot = env.unwrapped.scene["robot"]
names = robot.joint_names
limits = torch.zeros(len(names), device=robot.device)
for act in robot.actuators.values():
    lim = act.effort_limit if torch.is_tensor(act.effort_limit) else torch.full((len(act.joint_indices),), float(act.effort_limit))
    limits[act.joint_indices] = lim[0].to(robot.device) if lim.dim() > 1 else lim.to(robot.device)

demand, pinned = [], torch.zeros(len(names), device=robot.device)
obs = env.get_observations()
obs = obs[0] if isinstance(obs, tuple) else obs
with torch.inference_mode():
    for t in range(args.steps):
        obs, _, _, _ = env.step(policy(obs))
        if t < 100:  # skip the initial transient after reset
            continue
        demand.append(robot.data.computed_torque.abs().clone())
        pinned += (robot.data.applied_torque.abs() >= 0.98 * limits).float().mean(0)
d = torch.cat(demand, 0)  # (samples, joints)
n = len(demand)
res = {"task": args.task, "checkpoint": args.checkpoint, "samples_per_joint": int(d.shape[0]), "joints": {}}
for j, nm in enumerate(names):
    col = d[:, j]
    res["joints"][nm] = {
        "limit": round(float(limits[j]), 3),
        "rms": round(float(col.pow(2).mean().sqrt()), 3),
        "p95": round(float(col.quantile(0.95)), 3),
        "p99": round(float(col.quantile(0.99)), 3),
        "max": round(float(col.max()), 3),
        "pinned_frac": round(float(pinned[j] / n), 4),
    }
json.dump(res, open(args.out, "w"), indent=1)
env.close()
app.close()
