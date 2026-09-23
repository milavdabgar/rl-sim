"""Standalone diagnostic (2026-09-23): before investing in a full BC/imitation-learning
pipeline for LeRobot jump, answer a much cheaper question first -- is genuine free-flight
liftoff even KINEMATICALLY reachable for this robot's morphology/torque envelope at all,
independent of any exploration/learning problem?

Context: AiNex's own jump investigation (see HUMANOID_CURRICULUM.md's 2026-09-14/15
entries) concluded, after 4 reward-design generations and cross-platform validation
(including a real jump-capable quadruped, Unitree Go2), that naive per-timestep PPO with
independent joint-level Gaussian exploration essentially never samples a coordinated,
simultaneous whole-body extension by chance -- a structural exploration problem, not a
reward-design detail. Retrying the same naive-PPO approach on LeRobot would very likely
reproduce that exact documented dead end. The two real remaining paths (a structured
trajectory-generator action space, or imitation learning from a reference trajectory) both
require substantial new engineering, so it's worth checking CHEAPLY first whether a
hand-scripted, OPEN-LOOP crouch-then-explosive-extend joint trajectory can produce genuine
liftoff at all here -- no learning involved, just direct kinematic commands, reusing
diagnose_jump_checkpoint.py's own measurement methodology (root height, vertical velocity,
foot contact force) since aggregate numbers alone have repeatedly been misleading in this
project's jump work.

If this open-loop test succeeds, it validates BOTH that liftoff is physically reachable
AND gives a real reference trajectory to imitation-learn from (bypassing PPO's exploration
problem entirely, per AiNex's own recommended-but-unexplored option 2). If it fails even
open-loop, that's strong evidence of an actuator/morphology limit independent of any
learning method, and jump should likely be deprioritized entirely rather than attempting a
BC pipeline around a trajectory that doesn't work.

Joint sign convention is a guess from the default pose alone (hipy_.*=-0.1, knee_.*=0.2,
ankley_.*=-0.1 -- a natural micro-crouch pairing, suggesting more-negative hipy + more-
positive knee = deeper crouch). Exposed as CLI args so a wrong guess is a quick rerun,
not a rewrite, if the height moves the wrong direction on the first attempt.
"""
import argparse
import os
import sys
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--crouch_steps", type=int, default=40, help="Steps to ramp INTO the deep crouch.")
parser.add_argument("--extend_steps", type=int, default=6, help="Steps to ramp from crouch to full extension -- kept short for an explosive push-off.")
parser.add_argument("--hold_steps", type=int, default=20, help="Steps to hold the extended target before returning toward default.")
parser.add_argument("--hipy_crouch_delta", type=float, default=-0.6, help="Added to default hipy_.* (-0.1) at full crouch.")
parser.add_argument("--knee_crouch_delta", type=float, default=1.0, help="Added to default knee_.* (0.2) at full crouch.")
parser.add_argument("--ankley_crouch_delta", type=float, default=0.3, help="Added to default ankley_.* (-0.1) at full crouch (dorsiflex to keep foot flat while crouched).")
parser.add_argument("--hipy_extend_delta", type=float, default=0.3, help="Added to default hipy_.* at full extension (push past neutral toward slight backward lean, typical explosive hip extension).")
parser.add_argument("--knee_extend_delta", type=float, default=-0.2, help="Added to default knee_.* at full extension (toward straighter leg than the resting micro-crouch).")
parser.add_argument("--ankley_extend_delta", type=float, default=-0.5, help="Added to default ankley_.* at full extension (plantarflex -- push off the toes).")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "lerobot_humanoid_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

print("[JUMP-OL] creating env...", flush=True)
env = gym.make(args_cli.task, cfg=env_cfg)
print("[JUMP-OL] env created", flush=True)

robot = env.unwrapped.scene["robot"]
device = env.unwrapped.device
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
foot_body_ids, foot_body_names = contact_sensor.find_bodies([".*foot_subassembly.*"])
print(f"[JUMP-OL] foot bodies: {foot_body_names}", flush=True)

all_joint_ids, all_joint_names = robot.find_joints([".*"])
hipy_ids, _ = robot.find_joints(["hipy_.*"])
knee_ids, _ = robot.find_joints(["knee_.*"])
ankley_ids, _ = robot.find_joints(["ankley_.*"])
hipy_action_idx = [all_joint_ids.index(j) for j in hipy_ids]
knee_action_idx = [all_joint_ids.index(j) for j in knee_ids]
ankley_action_idx = [all_joint_ids.index(j) for j in ankley_ids]
print(f"[JUMP-OL] hipy_idx={hipy_action_idx} knee_idx={knee_action_idx} ankley_idx={ankley_action_idx}", flush=True)

default_joint_pos = robot.data.default_joint_pos.clone()
ACTION_SCALE = 0.5
num_actions = len(all_joint_ids)

def joint_target_to_action(target_full_pos):
    return (target_full_pos - default_joint_pos) / ACTION_SCALE

crouch_end = args_cli.crouch_steps
extend_end = crouch_end + args_cli.extend_steps
hold_end = extend_end + args_cli.hold_steps

obs, _ = env.reset()
heights, vzs, forces = [], [], []

print(f"[JUMP-OL] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs "
      f"(crouch 0-{crouch_end}, extend {crouch_end}-{extend_end}, hold {extend_end}-{hold_end})...",
      flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        target_pos = default_joint_pos.clone()
        if i < crouch_end:
            blend = i / max(1, crouch_end)  # 0 -> 1 ramping INTO crouch
        elif i < extend_end:
            blend = 1.0 - (i - crouch_end) / max(1, args_cli.extend_steps)  # 1 -> 0, crouch -> extend
        else:
            blend = 0.0  # holding at full extension

        if i < extend_end:
            # Interpolate between crouch delta (blend=1) and extend delta (blend=0)
            hipy_delta = blend * args_cli.hipy_crouch_delta + (1 - blend) * args_cli.hipy_extend_delta
            knee_delta = blend * args_cli.knee_crouch_delta + (1 - blend) * args_cli.knee_extend_delta
            ankley_delta = blend * args_cli.ankley_crouch_delta + (1 - blend) * args_cli.ankley_extend_delta
        else:
            hipy_delta = args_cli.hipy_extend_delta
            knee_delta = args_cli.knee_extend_delta
            ankley_delta = args_cli.ankley_extend_delta

        for idx in hipy_action_idx:
            target_pos[:, idx] = default_joint_pos[:, idx] + hipy_delta
        for idx in knee_action_idx:
            target_pos[:, idx] = default_joint_pos[:, idx] + knee_delta
        for idx in ankley_action_idx:
            target_pos[:, idx] = default_joint_pos[:, idx] + ankley_delta

        actions = joint_target_to_action(target_pos)
        obs, _, terminated, truncated, _ = env.step(actions)

        h = robot.data.root_pos_w[:, 2].clone()
        vz = robot.data.root_lin_vel_w[:, 2].clone()
        f = contact_sensor.data.net_forces_w[:, foot_body_ids]
        total_force = torch.sum(torch.norm(f, dim=-1), dim=-1)
        heights.append(h.cpu())
        vzs.append(vz.cpu())
        forces.append(total_force.cpu())

        if i % 20 == 0:
            print(f"[JUMP-OL] step {i}  phase_blend={blend:.2f}  mean_h={h.mean():.4f}  "
                  f"mean_vz={vz.mean():.4f}  mean_force={total_force.mean():.2f}", flush=True)

heights = torch.stack(heights)
vzs = torch.stack(vzs)
forces = torch.stack(forces)

print(f"\n[JUMP-OL] === Raw physical measurements over {args_cli.steps} steps ===", flush=True)
print(f"Root height  -- mean: {heights.mean():.4f}  std: {heights.std():.4f}  "
      f"min: {heights.min():.4f}  max: {heights.max():.4f}", flush=True)
print(f"Vertical vel -- mean: {vzs.mean():.4f}  std: {vzs.std():.4f}  "
      f"max(+): {vzs.max():.4f}  max(-): {vzs.min():.4f}", flush=True)
print(f"Foot force   -- mean: {forces.mean():.4f}  "
      f"frac below 5.0 (airborne-like): {(forces < 5.0).float().mean():.4f}", flush=True)

median_h = heights.median(dim=0).values
peak_excess = (heights - median_h.unsqueeze(0)).max(dim=0).values
print(f"\nPer-env peak height above own median -- mean: {peak_excess.mean():.4f}  "
      f"max: {peak_excess.max():.4f}", flush=True)
print(f"Envs with peak excess > 0.03m (plausible small hop): "
      f"{(peak_excess > 0.03).float().mean()*100:.1f}%", flush=True)
print(f"Envs with peak excess > 0.08m (clear jump): "
      f"{(peak_excess > 0.08).float().mean()*100:.1f}%", flush=True)

frac_airborne_steps = (forces < 5.0).float().mean(dim=0)
print(f"\nPer-env fraction of steps with total foot force < 5.0 (airborne-like) -- "
      f"mean: {frac_airborne_steps.mean():.4f}  max: {frac_airborne_steps.max():.4f}", flush=True)
print(f"Envs with ANY airborne-like step: {(frac_airborne_steps > 0).float().mean()*100:.1f}%", flush=True)

env.close()
simulation_app.close()
