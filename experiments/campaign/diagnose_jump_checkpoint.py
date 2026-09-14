"""Standalone diagnostic: loads a specific trained checkpoint and measures RAW physical
quantities (root height, vertical velocity, foot contact force) over real rollout steps.

Mandatory verification step for this project's jump-reward investigation -- aggregate
reward numbers have repeatedly been misleading (e.g. a static-crouch reward hack that
looked like a rising reward in earlier pick-and-place work). This script answers a
concrete physical question: is genuine, non-trivial vertical liftoff actually happening,
or is the "jump_velocity" reward number just walking-gait noise?

Usage: REGISTER_MODULE=ainex_register ISAACLAB_DIR=~/code/rl-sim/references/IsaacLab \
    venv-isaac/bin/python diagnose_jump_checkpoint.py --task Isaac-Velocity-Flat-AiNex-v0 \
    --checkpoint <path/to/model_XXXX.pt> --num_envs 16 --steps 400
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
agent_cfg.policy.noise_std_type = "scalar"

print("[DIAG] creating env...", flush=True)
env = gym.make(args_cli.task, cfg=env_cfg)
print("[DIAG] env created", flush=True)

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
print("[DIAG] wrapped env", flush=True)

runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
print("[DIAG] runner created, loading checkpoint...", flush=True)
runner.load(args_cli.checkpoint)
print("[DIAG] checkpoint loaded", flush=True)
policy = runner.get_inference_policy(device=env.unwrapped.device)
print("[DIAG] policy ready", flush=True)

asset = env.unwrapped.scene["robot"]
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
ank_body_ids, _ = contact_sensor.find_bodies(".*ank_roll_link")

obs = env.get_observations()
heights, vzs, forces = [], [], []

print(f"[DIAG] Loaded checkpoint: {args_cli.checkpoint}")
print(f"[DIAG] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...")

with torch.inference_mode():
    for i in range(args_cli.steps):
        if i % 10 == 0:
            print(f"[DIAG] step {i}", flush=True)
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        h = asset.data.root_pos_w[:, 2].clone()
        vz = asset.data.root_lin_vel_w[:, 2].clone()
        f = contact_sensor.data.net_forces_w[:, ank_body_ids]
        total_force = torch.sum(torch.norm(f, dim=-1), dim=-1)
        heights.append(h.cpu())
        vzs.append(vz.cpu())
        forces.append(total_force.cpu())

print("[DIAG] rollout loop finished, stacking tensors...", flush=True)
heights = torch.stack(heights)  # [steps, num_envs]
vzs = torch.stack(vzs)
forces = torch.stack(forces)

print(f"\n[DIAG] === Raw physical measurements over {args_cli.steps} steps ===")
print(f"Root height  -- mean: {heights.mean():.4f}  std: {heights.std():.4f}  "
      f"min: {heights.min():.4f}  max: {heights.max():.4f}")
print(f"Vertical vel -- mean: {vzs.mean():.4f}  std: {vzs.std():.4f}  "
      f"max(+): {vzs.max():.4f}  max(-): {vzs.min():.4f}")
print(f"Foot force   -- mean: {forces.mean():.4f}  "
      f"frac below 5.0 (airborne-like): {(forces < 5.0).float().mean():.4f}")

# per-env peak height above their own median (proxy for standing height), to check if
# ANY env shows a genuine, isolated liftoff event rather than just gait oscillation
median_h = heights.median(dim=0).values  # [num_envs]
peak_excess = (heights - median_h.unsqueeze(0)).max(dim=0).values
print(f"\nPer-env peak height above own median -- mean: {peak_excess.mean():.4f}  "
      f"max: {peak_excess.max():.4f}")
print(f"Envs with peak excess > 0.03m (plausible small hop): "
      f"{(peak_excess > 0.03).float().mean()*100:.1f}%")
print(f"Envs with peak excess > 0.08m (clear jump): "
      f"{(peak_excess > 0.08).float().mean()*100:.1f}%")

# fraction of both-feet-simultaneously-airborne steps (genuine liftoff, not single-leg swing)
frac_airborne_steps = (forces < 5.0).float().mean(dim=0)  # per-env
print(f"\nPer-env fraction of steps with total foot force < 5.0 (airborne-like) -- "
      f"mean: {frac_airborne_steps.mean():.4f}  max: {frac_airborne_steps.max():.4f}")
print("[DIAG] analysis complete, closing env...", flush=True)

env.close()
print("[DIAG] env closed, closing sim app...", flush=True)
simulation_app.close()
print("[DIAG] done", flush=True)
