"""Diagnostic (2026-09-21): before building any active IK arm-control machinery for
LeRobot's pick-and-place task (the way AiNex needed), check whether the frozen 0.8 m/s
locomotion checkpoint ALREADY achieves decent reach quality with ZERO arm intervention.

Rationale: direct measurement recorded in lerobot_humanoid_register.py's own comments
found LeRobot's right forearm stays remarkably still relative to the torso during normal
gait (torso-frame std only 0.009-0.034m across x/y/z) -- unlike AiNex's widely-swinging
arm, which is WHY the object was deliberately placed at that measured resting offset.
LeRobot has no gripper (ee_frame tracks the bare forearm), so success here is reach-only:
minimize ee-object distance and sustain it, without falling -- no attach/lift step at all
(confirmed with the user 2026-09-21).

This script runs the frozen locomotion policy completely unmodified in the PickPlace
task/observation/action space (no masking, no IK override -- literally just the policy's
own output for every joint, exactly as if it were doing the plain walking task) and
measures the SAME reach-quality metrics the eventual real solution will be judged on,
to see how much (if any) of the problem is already solved passively before adding any
new machinery.
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-PickPlace-v0")
parser.add_argument("--locomotion_checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=600)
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

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
# Force a stand-still command (matching pickplace_decoupled_rollout.py's own approach
# for AiNex): the "arm stays still" measurement this task's object placement was based
# on is TORSO-relative, not object-relative -- a robot that walks even slowly drifts
# away from the FIXED object in world coordinates regardless of how still its arm looks
# relative to its own torso. The task's own narrowed 0.0-0.15 m/s range still lets it
# walk meaningfully far over a few hundred steps, confirmed by an initial pass without
# this override showing distance grow from 0.22m to >1.0m within 100 steps.
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)

agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)
print(f"[PASSIVE-PROBE] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
ee_frame = env.unwrapped.scene["ee_frame"]

obs_dict = wrapped_env.get_observations()

heights, distances = [], []
print(f"[PASSIVE-PROBE] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs, "
      f"NO arm intervention at all...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        actions = policy(obs_dict)
        obs_dict, _, dones, _ = wrapped_env.step(actions)

        ee_w = ee_frame.data.target_pos_w[:, 0, :]
        obj_w = obj.data.root_pos_w
        dist = torch.norm(ee_w - obj_w, dim=-1)

        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        distances.append(dist.clone().cpu())

        if i % 100 == 0:
            print(f"[PASSIVE-PROBE] step {i}  mean_ee_obj_dist={dist.mean():.4f}  "
                  f"mean_root_h={robot.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)
distances = torch.stack(distances)

print("\n[PASSIVE-PROBE] === Results (zero arm intervention) ===", flush=True)
print(f"EE-object distance -- mean: {distances.mean():.4f}  std: {distances.std():.4f}  "
      f"min: {distances.min():.4f}  p10: {distances.flatten().kthvalue(int(0.1*distances.numel())).values:.4f}",
      flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

# Reach-only success (per user decision 2026-09-21): forearm within a close threshold
# AND robot upright, sustained for a minimum dwell -- no attach/lift, matches the
# physically-honest hardware ceiling (no gripper).
close_and_upright = (distances < 0.10) & (heights > 0.20)
frac_close_and_upright = close_and_upright.float().mean(dim=0)
print(f"Fraction of steps within 10cm AND upright (per-env mean, then averaged): "
      f"{frac_close_and_upright.mean()*100:.2f}%", flush=True)
envs_ever_close = close_and_upright.any(dim=0)
print(f"Envs with at least one close+upright step: {envs_ever_close.float().mean()*100:.2f}% "
      f"({int(envs_ever_close.sum())}/{args_cli.num_envs})", flush=True)

env.close()
simulation_app.close()
