"""Decoupled-architecture pick-and-place for LeRobot: freezes LeRobot's already-validated
walking policy for legs+head, and drives the RIGHT arm with classical inverse kinematics
(not RL) toward the object -- the same architecture pattern that got AiNex from 6 failed
from-scratch joint-RL rounds to a real 37.89% success rate (see
pickplace_decoupled_rollout.py and HUMANOID_CURRICULUM.md's 2026-09-15 entries).

LeRobot has NO gripper hardware at all (ee_frame tracks a bare forearm link, confirmed
this campaign) -- so unlike AiNex, there is no grasp/attach/lift step here. Success is
reach-only, per the user's explicit 2026-09-21 decision: the forearm gets close to the
object and STAYS close (a sustained dwell), while the robot remains upright. No fake
attach mechanism, no scripted lift.

Also note (2026-09-21): the object's own placement had a real bug -- it was positioned
essentially at the robot's own naturally-resting forearm spot, causing the resting arm to
continuously push the object off its platform (fixed in lerobot_humanoid_register.py,
see that file's own comment). And a passive-only probe (pickplace_lerobot_passive_probe.py)
showed the frozen policy's own unmodified arm output drifts away from the object over
time (0.18m -> 0.75m over 600 steps) even at zero commanded velocity -- confirming genuine
active reach correction (this script) is needed, not solvable by placement alone.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-PickPlace-v0")
parser.add_argument("--locomotion_checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--reach_threshold", type=float, default=0.08)
parser.add_argument("--ik_lambda", type=float, default=0.2,
                     help="DLS damping coefficient (isaaclab default 0.01). Lower = closer to a true "
                          "pseudo-inverse (more aggressive/precise correction, more prone to jitter near "
                          "singularities); higher = smoother/steadier but slower convergence. Swept "
                          "2026-09-21 {0.001,0.01,0.05,0.1,0.2,0.4,0.8} against the sustained "
                          "close+upright metric (the identified bottleneck: ~85% ever-reach but only "
                          "~13% sustained at the isaaclab default 0.01): 0.2 is the sweet spot (~16% "
                          "sustained, up from ~12%), trading some ever-reach rate (~80% vs ~85%) for "
                          "materially better hold quality once close. Both neighbors (0.1, 0.4) and both "
                          "extremes (0.001, 0.8) are worse -- confirmed via a repeat run at 0.2 that this "
                          "is a real, reproducible peak, not noise. See HUMANOID_CURRICULUM.md.")
parser.add_argument("--controller_mode", type=str, default="chase", choices=["chase", "dwell_lock"],
                     help="'chase': continuously re-target the object's live position every step "
                          "(original behavior). 'dwell_lock': once within reach_threshold, freeze the "
                          "IK target at the current ee position and hold it there for the rest of the "
                          "episode instead of continuing to re-solve toward the live object position -- "
                          "matches AiNex's own approach/dwell state machine, which avoids the small "
                          "jitter/overshoot a continuously-live IK target can cause right at the "
                          "threshold boundary. A/B'd 2026-09-21 to test whether this improves sustained "
                          "close+upright time (the identified remaining gap: ~85% ever-reach but only "
                          "~13% sustained with 'chase').")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "lerobot_humanoid_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
# Stand still -- matching AiNex's own decoupled script and confirmed necessary here too
# (the passive-reach probe showed the object-relative drift is present even under this
# task's own already-narrow 0.0-0.15 m/s command range).
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

env = gym.make(args_cli.task, cfg=env_cfg)
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)
print(f"[LEROBOT-DECOUPLED] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
device = wrapped_env.unwrapped.device

ALL_JOINT_NAMES = [".*"]
all_joint_ids, all_joint_names = robot.find_joints(ALL_JOINT_NAMES)
# Right arm only: shoulder1/2/3 + elbow, per lerobot_humanoid_register.py's own joint
# naming (no wrist, no gripper -- LeRobot's asset has no hand/gripper link at all).
arm_joint_ids, arm_joint_names = robot.find_joints(
    ["shoulder1_right", "shoulder2_right", "shoulder3_right", "elbow_right"]
)
# Bare "forarm_subassembly" (no "_2" suffix) is the RIGHT forearm -- confirmed by matching
# the ee_frame's own target prim path in LeRobotPickPlaceEnvCfg.
ee_body_ids, ee_body_names = robot.find_bodies(["forarm_subassembly"])
ee_body_idx = ee_body_ids[0]
print(f"[LEROBOT-DECOUPLED] arm_joint_ids: {arm_joint_ids} ({arm_joint_names})", flush=True)
print(f"[LEROBOT-DECOUPLED] ee_body_idx: {ee_body_idx} ({ee_body_names})", flush=True)

arm_action_idx = [all_joint_ids.index(j) for j in arm_joint_ids]

ik_cfg = DifferentialIKControllerCfg(command_type="position", use_relative_mode=False, ik_method="dls",
                                      ik_params={"lambda_val": args_cli.ik_lambda})
ik_controller = DifferentialIKController(cfg=ik_cfg, num_envs=args_cli.num_envs, device=device)

# Floating-base articulation: physx jacobian's joint dimension includes the 6 virtual DOF
# of the free-floating base before the actuated joints (same +6 offset AiNex's own script
# uses, matching Isaac Lab's own DifferentialInverseKinematicsAction implementation).
jacobi_arm_joint_ids = [i + 6 for i in arm_joint_ids]
ACTION_SCALE = 0.5  # matches velocity_env_cfg.py's stock JointPositionActionCfg(scale=0.5)

default_joint_pos = robot.data.default_joint_pos.clone()

# Mask the right arm's own obs slots so the frozen locomotion policy always perceives
# them as at rest, matching what it trained under (same technique as AiNex's script;
# obs layout here is base_lin_vel(3)+base_ang_vel(3)+projected_gravity(3)+
# velocity_commands(3)+joint_pos_rel(20)+joint_vel_rel(20)+last_action(20)=72).
def mask_arm_from_obs(obs_tensor):
    masked = obs_tensor.clone()
    for idx in arm_action_idx:
        masked[:, 12 + idx] = 0.0  # joint_pos_rel
        masked[:, 32 + idx] = 0.0  # joint_vel_rel
        masked[:, 52 + idx] = 0.0  # last_action
    return masked


obs = wrapped_env.get_observations()
heights, ee_obj_dists = [], []

# dwell_lock state (2026-09-21 A/B, see --controller_mode help): PHASE_APPROACH chases
# the live object position (same as 'chase'); once within reach_threshold, switch to
# PHASE_LOCK and freeze the IK target at the ee position AT THAT MOMENT, holding it for
# the rest of the episode -- matches AiNex's own approach/dwell pattern.
PHASE_APPROACH, PHASE_LOCK = 0, 1
phase = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
locked_target = torch.zeros(args_cli.num_envs, 3, device=device)

from rollout_recorder import RolloutRecorder  # opt-in (ROLLOUT_LOG=...) pose log for replay videos
rec = RolloutRecorder(env.unwrapped, objects=("object", "object_platform"))
print(f"[LEROBOT-DECOUPLED] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs "
      f"(reach-only, no gripper, controller_mode={args_cli.controller_mode})...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        policy_actions = policy(mask_arm_from_obs(obs))

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()
        ee_obj_dist = torch.norm(obj_pos - ee_pos, dim=1)

        if args_cli.controller_mode == "dwell_lock":
            entering_lock = (phase == PHASE_APPROACH) & (ee_obj_dist < args_cli.reach_threshold)
            locked_target[entering_lock] = ee_pos[entering_lock].clone()
            phase[entering_lock] = PHASE_LOCK
            target_pos = torch.where(phase.unsqueeze(-1) == PHASE_APPROACH, obj_pos, locked_target)
        else:
            target_pos = obj_pos

        jacobian_full = robot.root_physx_view.get_jacobians()
        jacobian_pos = jacobian_full[:, ee_body_idx, 0:3, :][:, :, jacobi_arm_joint_ids]

        arm_joint_pos_curr = robot.data.joint_pos[:, arm_joint_ids]
        ik_controller.set_command(target_pos, ee_pos=ee_pos, ee_quat=ee_quat)
        arm_joint_pos_des_raw = ik_controller.compute(ee_pos, ee_quat, jacobian_pos, arm_joint_pos_curr)
        # Same rate-limiting AiNex's script needed -- a one-shot IK solve toward the full
        # position error can demand a sudden joint reconfiguration a torque-limited PD
        # controller can't track smoothly, destabilizing the frozen locomotion policy's
        # balance.
        MAX_ARM_DQ = 0.08  # rad per control step (2026-09-21: tested 0.03->0.08->0.15; 0.08 best, see HUMANOID_CURRICULUM.md)
        arm_delta = torch.clamp(arm_joint_pos_des_raw - arm_joint_pos_curr, min=-MAX_ARM_DQ, max=MAX_ARM_DQ)
        arm_joint_pos_des = arm_joint_pos_curr + arm_delta

        final_actions = policy_actions.clone()
        arm_action = (arm_joint_pos_des - default_joint_pos[:, arm_joint_ids]) / ACTION_SCALE
        final_actions[:, arm_action_idx] = arm_action

        obs, _, dones, _ = wrapped_env.step(final_actions)

        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            phase[done_ids] = PHASE_APPROACH

        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        ee_obj_dists.append(ee_obj_dist.clone().cpu())
        rec.step(ee_obj_dist=ee_obj_dist, root_height=robot.data.root_pos_w[:, 2] - env.unwrapped.scene.env_origins[:, 2])

        if i % 100 == 0:
            print(f"[LEROBOT-DECOUPLED] step {i}  mean_ee_obj_dist={ee_obj_dist.mean():.4f}"
                  f"  mean_root_h={robot.data.root_pos_w[:, 2].mean():.4f}"
                  f"  frac_locked={(phase == PHASE_LOCK).float().mean():.4f}", flush=True)

rec.save()
heights = torch.stack(heights)
ee_obj_dists = torch.stack(ee_obj_dists)

print("\n[LEROBOT-DECOUPLED] === Results over rollout (reach-only) ===", flush=True)
print(f"Root height     -- mean: {heights.mean():.4f}  std: {heights.std():.4f}", flush=True)
print(f"EE-object dist  -- mean: {ee_obj_dists.mean():.4f}  min: {ee_obj_dists.min():.4f}"
      f"  p10: {ee_obj_dists.flatten().kthvalue(int(0.1*ee_obj_dists.numel())).values:.4f}", flush=True)

fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell (root height < 0.15m) at any point: {fell.float().mean()*100:.2f}%", flush=True)

# Reach-only success (per user decision 2026-09-21): forearm within reach_threshold AND
# robot upright (>0.20m) at the SAME step. Report both "ever achieved" and "fraction of
# steps sustained" -- the latter matters more here than for AiNex's grasp case, since
# there's no scripted attach to lock in a momentary success; genuine value requires
# actually holding position near the object, not just touching it once.
close_and_upright = (ee_obj_dists < args_cli.reach_threshold) & (heights > 0.20)
ever_close = close_and_upright.any(dim=0)
frac_close = close_and_upright.float().mean(dim=0)
print(f"Envs that ever reached within {args_cli.reach_threshold}m while upright: "
      f"{ever_close.float().mean()*100:.2f}% ({int(ever_close.sum())}/{args_cli.num_envs})", flush=True)
print(f"Mean fraction of the WHOLE rollout spent close+upright (sustained-reach quality): "
      f"{frac_close.mean()*100:.2f}%", flush=True)
# Among envs that ever got close, how long do they typically sustain it (once first
# reached)? Gives a sense of whether reach quality is "touch and slip away" or "hold."
if ever_close.any():
    print(f"Among envs that ever got close: mean fraction of rollout close+upright: "
          f"{frac_close[ever_close].mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
