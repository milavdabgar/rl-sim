"""Decoupled-architecture pick-and-place: freezes AiNex's already-validated walking policy
for the legs+head, and drives the arm with classical inverse kinematics (not RL) toward the
object, closing the gripper on approach. Matches the architecture used by Isaac Lab's own
flagship humanoid loco-manipulation task (locomanipulation/pick_place, Unitree G1) and every
named humanoid loco-manipulation paper researched for this project -- see
HUMANOID_CURRICULUM.md 2026-09-15 entries for the full rationale and the six from-scratch
joint-RL experiments (round 1-3) that motivated this pivot.

No PPO training happens here at all: the legs+head action comes straight from a frozen,
already-trained checkpoint; the arm+gripper action is computed fresh every step from
Isaac Lab's own DifferentialIKController plus a simple proximity-gated gripper heuristic.
This script is a rollout/verification tool (matching this project's other diagnose_*.py
scripts), not a curriculum.sh training job -- there's nothing to train.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--locomotion_checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--grasp_threshold", type=float, default=0.08)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
# Force a zero velocity command -- the frozen locomotion policy's default command range
# (0.0-0.3 m/s) would otherwise have it try to walk away from the stationary object on
# many envs, which is what was driving ee_obj_dist UP over time in the first test (0.15 ->
# 0.39m) rather than down. Standing still under a zero command is well within this
# checkpoint's own training distribution (it's the low end of its trained range, not an
# out-of-distribution isolation the way round 1's from-scratch zero-velocity attempts were).
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
agent_cfg.policy.noise_std_type = "scalar"

env = gym.make(args_cli.task, cfg=env_cfg)
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)
print(f"[DECOUPLED] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
device = wrapped_env.unwrapped.device

ALL_JOINT_NAMES = [".*"]
all_joint_ids, all_joint_names = robot.find_joints(ALL_JOINT_NAMES)
arm_joint_ids, arm_joint_names = robot.find_joints(["l_sho_pitch", "l_sho_roll", "l_el_pitch", "l_el_yaw"])
gripper_joint_ids, _ = robot.find_joints(["l_gripper"])
ee_body_ids, ee_body_names = robot.find_bodies(["l_gripper_link"])
ee_body_idx = ee_body_ids[0]
print(f"[DECOUPLED] all_joint_names order: {all_joint_names}", flush=True)
print(f"[DECOUPLED] arm_joint_ids: {arm_joint_ids} ({arm_joint_names})", flush=True)
print(f"[DECOUPLED] gripper_joint_ids: {gripper_joint_ids}", flush=True)
print(f"[DECOUPLED] ee_body_idx: {ee_body_idx} ({ee_body_names})", flush=True)

# index of arm/gripper joints WITHIN the action vector's own joint ordering (all_joint_ids)
arm_action_idx = [all_joint_ids.index(j) for j in arm_joint_ids]
gripper_action_idx = [all_joint_ids.index(j) for j in gripper_joint_ids]

ik_cfg = DifferentialIKControllerCfg(command_type="position", use_relative_mode=False, ik_method="dls")
ik_controller = DifferentialIKController(cfg=ik_cfg, num_envs=args_cli.num_envs, device=device)

# AiNex is a floating-base articulation: the physx jacobian's joint dimension includes the
# 6 virtual DOF of the free-floating base before the actuated joints (see Isaac Lab's own
# DifferentialInverseKinematicsAction implementation, task_space_actions.py, which applies
# this same +6 offset for any non-fixed-base articulation).
jacobi_arm_joint_ids = [i + 6 for i in arm_joint_ids]
ACTION_SCALE = 0.5  # matches velocity_env_cfg.py's stock JointPositionActionCfg(scale=0.5)

default_joint_pos = robot.data.default_joint_pos.clone()

# The frozen locomotion policy's observations include joint_pos_rel/joint_vel_rel/
# last_action for ALL 24 joints (Isaac Lab's own stock ObservationsCfg, confirmed via
# velocity_env_cfg.py: base_lin_vel(3)+base_ang_vel(3)+projected_gravity(3)+
# velocity_commands(3)+joint_pos_rel(24)+joint_vel_rel(24)+last_action(24)=84) -- so it
# would otherwise perceive the arm's true, IK-driven state, which it never saw during its
# own walking-only training. Isaac Lab's own G1 locomanipulation task avoids this exact
# problem by giving its frozen locomotion policy a SEPARATE observation group that excludes
# arm state entirely (mdp/actions.py's AgileBasedLowerBodyAction reads
# env.obs_buf["lower_body_policy"], not the full observation). AiNex's task has no such
# group split, so instead mask the arm+gripper slots directly: force the policy to always
# perceive those joints as being at rest (matching what it trained under), regardless of
# what the arm is actually doing.
arm_gripper_action_idx = arm_action_idx + gripper_action_idx


def mask_arm_from_obs(obs_tensor):
    masked = obs_tensor.clone()
    for idx in arm_gripper_action_idx:
        masked[:, 12 + idx] = 0.0  # joint_pos_rel
        masked[:, 36 + idx] = 0.0  # joint_vel_rel
        masked[:, 60 + idx] = 0.0  # last_action
    return masked


obs = wrapped_env.get_observations()
heights, obj_heights, ee_obj_dists = [], [], []

print(f"[DECOUPLED] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        policy_actions = policy(mask_arm_from_obs(obs))

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        target_pos = obj.data.root_pos_w.clone()

        jacobian_full = robot.root_physx_view.get_jacobians()
        jacobian_pos = jacobian_full[:, ee_body_idx, 0:3, :][:, :, jacobi_arm_joint_ids]

        arm_joint_pos_curr = robot.data.joint_pos[:, arm_joint_ids]
        ik_controller.set_command(target_pos, ee_pos=ee_pos, ee_quat=ee_quat)
        arm_joint_pos_des_raw = ik_controller.compute(ee_pos, ee_quat, jacobian_pos, arm_joint_pos_curr)
        # Rate-limit the IK solution: the DLS solve computes a one-shot delta toward
        # closing the FULL current position error every step, which can demand a large,
        # sudden joint reconfiguration (e.g. from the arm's tucked rest pose straight to
        # reaching) that a torque-limited PD controller cannot track smoothly, causing the
        # kind of violent joint-torque transients that were destabilizing the frozen
        # locomotion policy's balance (average episode length was only ~15 steps before
        # this fix). Matches the reference scripted controller's own MAX_DQ_STEP clipping
        # (lerobot_mujoco_sim/controllers/scripted_fsm_controller.py) -- cap the per-step
        # joint change instead of jumping straight to the one-shot IK target.
        MAX_ARM_DQ = 0.03  # rad per control step
        arm_delta = torch.clamp(arm_joint_pos_des_raw - arm_joint_pos_curr, min=-MAX_ARM_DQ, max=MAX_ARM_DQ)
        arm_joint_pos_des = arm_joint_pos_curr + arm_delta

        ee_obj_dist = torch.norm(target_pos - ee_pos, dim=1)
        gripper_closed = (ee_obj_dist < args_cli.grasp_threshold).float()
        # gripper joint: -1.5 (open) to +1.5 (closed), per arm_poses.py's own named poses
        gripper_target = gripper_closed * 1.5 + (1.0 - gripper_closed) * (-1.5)

        final_actions = policy_actions.clone()
        arm_action = (arm_joint_pos_des - default_joint_pos[:, arm_joint_ids]) / ACTION_SCALE
        gripper_action = (
            gripper_target.unsqueeze(-1) - default_joint_pos[:, gripper_joint_ids]
        ) / ACTION_SCALE
        final_actions[:, arm_action_idx] = arm_action
        final_actions[:, gripper_action_idx] = gripper_action

        obs, _, dones, _ = wrapped_env.step(final_actions)

        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        obj_heights.append(obj.data.root_pos_w[:, 2].clone().cpu())
        ee_obj_dists.append(ee_obj_dist.clone().cpu())

        if dones.any():
            done_ids = dones.nonzero(as_tuple=True)[0]
            obj_h_after_reset = obj.data.root_pos_w[done_ids, 2]
            print(f"[DECOUPLED] step {i}: {int(dones.sum())} env(s) done, "
                  f"obj height right after reset for those envs: {obj_h_after_reset.tolist()}", flush=True)

        if i % 50 == 0:
            print(f"[DECOUPLED] step {i}  mean_ee_obj_dist={ee_obj_dist.mean():.4f}"
                  f"  mean_root_h={robot.data.root_pos_w[:, 2].mean():.4f}"
                  f"  mean_obj_h={obj.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)
obj_heights = torch.stack(obj_heights)
ee_obj_dists = torch.stack(ee_obj_dists)

print("\n[DECOUPLED] === Results over rollout ===", flush=True)
print(f"Root height     -- mean: {heights.mean():.4f}  std: {heights.std():.4f}", flush=True)
print(f"Object height   -- mean: {obj_heights.mean():.4f}  max: {obj_heights.max():.4f}"
      f"  start: {obj_heights[0].mean():.4f}", flush=True)
print(f"EE-object dist  -- mean: {ee_obj_dists.mean():.4f}  min: {ee_obj_dists.min():.4f}"
      f"  p10: {ee_obj_dists.flatten().kthvalue(int(0.1*ee_obj_dists.numel())).values:.4f}", flush=True)

obj_start_h = obj_heights[0].unsqueeze(0)
lifted = (obj_heights > obj_start_h + 0.03).any(dim=0)
print(f"Envs with object lifted >3cm above its own start height at any point:"
      f" {lifted.float().mean()*100:.2f}%  ({int(lifted.sum())}/{args_cli.num_envs})", flush=True)

fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell (root height < 0.15m) at any point: {fell.float().mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
