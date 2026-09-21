"""Measures where LeRobot's CURRENT best locomotion checkpoint (C182/C184, 0.8 m/s,
num_envs=8192 polish phase) naturally rests its right forearm, in both world and
torso-relative frames, while standing still (zero velocity command).

The existing PickPlace object placement (0.23, -0.09, 0.82) was calibrated against an
old checkpoint (C070, an early bend-down+walk skill) -- a fresh passive-reach probe
using C182 instead showed ee-object distance stabilizing around 0.95m, not the ~0.22m
the old calibration would predict, meaning C182's natural resting pose differs enough
from C070's that the object placement no longer makes sense for it. Re-measuring here
rather than reusing a stale calibration.

Uses the plain flat-walking task (no object, no ee_frame yet) so this works standalone
without needing the PickPlace scene at all -- computes the forearm's own world position
directly from the robot's body pose.
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-v0")
parser.add_argument("--locomotion_checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "lerobot_humanoid_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab.utils.math as math_utils

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)

agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)
print(f"[MEASURE] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
forearm_ids, forearm_names = robot.find_bodies(["forarm_subassembly"])
torso_ids, torso_names = robot.find_bodies(["torso_subassembly"])
print(f"[MEASURE] forearm body: {forearm_names}  torso body (deepest match): {torso_names}", flush=True)
forearm_idx = forearm_ids[-1]  # deepest nested match, matching the ee_frame cfg's own path
torso_idx = torso_ids[-1]

obs_dict = wrapped_env.get_observations()

world_pos, torso_rel_pos, root_h = [], [], []
with torch.inference_mode():
    for i in range(args_cli.steps):
        actions = policy(obs_dict)
        obs_dict, _, dones, _ = wrapped_env.step(actions)

        fa_pos_w = robot.data.body_pos_w[:, forearm_idx]
        torso_pos_w = robot.data.body_pos_w[:, torso_idx]
        torso_quat_w = robot.data.body_quat_w[:, torso_idx]

        rel = fa_pos_w - torso_pos_w
        rel_in_torso_frame = math_utils.quat_apply_inverse(torso_quat_w, rel)

        world_pos.append(fa_pos_w.clone().cpu())
        torso_rel_pos.append(rel_in_torso_frame.clone().cpu())
        root_h.append(robot.data.root_pos_w[:, 2].clone().cpu())

        if i % 50 == 0:
            print(f"[MEASURE] step {i}  mean_fa_world={fa_pos_w.mean(dim=0).tolist()}  "
                  f"mean_torso_rel={rel_in_torso_frame.mean(dim=0).tolist()}", flush=True)

world_pos = torch.stack(world_pos)   # [T, N, 3]
torso_rel_pos = torch.stack(torso_rel_pos)
root_h = torch.stack(root_h)

# Only use the settled window (skip the first 50 steps -- initial physics settling,
# confirmed by the passive-reach probe to stabilize by ~step 100).
settled = slice(50, None)
wp = world_pos[settled].reshape(-1, 3)
trp = torso_rel_pos[settled].reshape(-1, 3)

print("\n[MEASURE] === Settled-window forearm position (steps 50+) ===", flush=True)
print(f"World-frame forearm pos   -- mean: {wp.mean(dim=0).tolist()}  std: {wp.std(dim=0).tolist()}", flush=True)
print(f"Torso-relative forearm pos -- mean: {trp.mean(dim=0).tolist()}  std: {trp.std(dim=0).tolist()}", flush=True)
print(f"Root height -- mean: {root_h[settled].mean():.4f}  std: {root_h[settled].std():.4f}", flush=True)

env.close()
simulation_app.close()
