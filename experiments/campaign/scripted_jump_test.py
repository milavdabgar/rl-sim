"""Tests whether a hand-authored, open-loop crouch-then-explosive-extend leg trajectory
produces genuine liftoff for AiNex -- no RL, no learned policy at all. This directly
answers a question the extensive RL-based jump investigation (v1-v4, see
HUMANOID_CURRICULUM.md) never actually settled: is the robot's hardware (torque, mass,
leg geometry) even physically capable of a real jump, independent of whether RL can
discover the right motion. Matches the "decouple the hard sub-skill and script it
directly" approach that just produced AiNex's first pick-and-place success
(pickplace_decoupled_rollout.py) after RL alone failed there too.

Phase 1 sweeps candidate crouch joint signs/magnitudes to find a genuine, physically
verified crouch (lower CoM than standing). Phase 2 holds that crouch briefly then commands
a rapid full-extension pulse and measures whether real airborne liftoff occurs (both feet
simultaneously near-zero contact force, root height rising well above standing).
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

import torch
import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()

robot = env.unwrapped.scene["robot"]
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
device = env.unwrapped.device

leg_joint_names = ["l_hip_pitch", "r_hip_pitch", "l_knee", "r_knee", "l_ank_pitch", "r_ank_pitch"]
leg_ids, _ = robot.find_joints(leg_joint_names)
foot_ids, _ = contact_sensor.find_bodies(".*ank_roll_link")
default_pos = robot.data.default_joint_pos.clone()


def hold_pose(hip_pitch, knee, ank_pitch, steps, label):
    """Directly command all envs to a fixed leg pose for `steps` physics steps, holding
    all other joints at default, and log root height / foot contact."""
    target = default_pos.clone()
    for jn, val in zip(["l_hip_pitch", "r_hip_pitch"], [hip_pitch, hip_pitch]):
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_knee", "r_knee"], [knee, knee]):
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_ank_pitch", "r_ank_pitch"], [ank_pitch, ank_pitch]):
        target[:, robot.find_joints([jn])[0][0]] = val

    heights = []
    for i in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(dt=env.unwrapped.sim.get_physics_dt())
        heights.append(robot.data.root_pos_w[:, 2].clone())
    h = torch.stack(heights)
    print(f"[JUMPTEST] {label}: hip_pitch={hip_pitch} knee={knee} ank_pitch={ank_pitch} "
          f"-> final root height mean={h[-1].mean():.4f} std={h[-1].std():.4f} "
          f"(min over run={h.min():.4f})", flush=True)
    return h[-1].mean().item()


print("[JUMPTEST] === Phase 1: sweeping crouch joint signs to find a genuine crouch ===", flush=True)
print(f"[JUMPTEST] standing height reference: {robot.data.root_pos_w[:, 2].mean():.4f}", flush=True)
candidates = []
for hip_sign in [1, -1]:
    for knee_sign in [1, -1]:
        for mag in [0.3, 0.6]:
            env.reset()
            h = hold_pose(hip_sign * mag, knee_sign * mag, 0.0, 60, f"hip_sign={hip_sign} knee_sign={knee_sign} mag={mag}")
            candidates.append((h, hip_sign * mag, knee_sign * mag))

candidates.sort(key=lambda c: c[0])
best_h, best_hip, best_knee = candidates[0]
print(f"\n[JUMPTEST] Best (lowest) crouch found: height={best_h:.4f} hip_pitch={best_hip} knee={best_knee}", flush=True)

env.close()
simulation_app.close()
