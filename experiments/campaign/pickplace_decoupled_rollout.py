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
parser.add_argument("--object_size", type=float, default=0.04)
parser.add_argument("--collect_demos", type=str, default=None,
                     help="If set, save (obs, action) trajectories for episodes that achieve a genuine "
                          "lift to this directory, as a first demonstration dataset toward imitation "
                          "learning (matching the real-systems pattern found in research: scripted/"
                          "hybrid success -> collected demos -> distilled learned policy, e.g. the local "
                          "lerobot_mujoco_sim reference repo's own scripted-FSM-then-ACT workflow).")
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
import isaaclab.utils.math as math_utils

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
if args_cli.object_size != 0.04:
    # Temporarily enlarge the object -- a standard RL/robotics curriculum trick (make the
    # grasp mechanically forgiving first, validate the architecture works at all, then
    # shrink back down) -- after the measured 2.6cm mesh-offset correction improved
    # contact rate (36%->47%) but still produced zero successful lifts, suggesting contact
    # remains incidental/grazing rather than a genuine, sustained two-sided grip on a
    # small 4cm cube.
    env_cfg.scene.object.spawn.size = (args_cli.object_size,) * 3
    print(f"[DECOUPLED] Object size overridden to {args_cli.object_size}m cube", flush=True)
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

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
print(f"[DECOUPLED] l_gripper soft_joint_pos_limits: {robot.data.soft_joint_pos_limits[0, gripper_joint_ids]}", flush=True)
print(f"[DECOUPLED] l_gripper effort_limit: {robot.root_physx_view.get_dof_max_forces()[0, gripper_joint_ids]}", flush=True)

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


contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
gripper_body_ids, _ = contact_sensor.find_bodies(["l_gripper_link"])

obs = wrapped_env.get_observations()
heights, obj_heights, ee_obj_dists = [], [], []
gripper_joint_positions, gripper_contact_forces = [], []

# Demo collection (2026-09-15): per-env rolling buffer of (obs, final_action) pairs since
# that env's last reset. Flushed to disk on episode end ONLY if that episode achieved a
# genuine lift (>3cm) -- building a first demonstration dataset toward imitation learning,
# matching the real-systems pattern found in research (scripted/hybrid success -> collected
# demos -> distilled learned policy).
demo_buffers = [[] for _ in range(args_cli.num_envs)]
episode_had_lift = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
saved_demo_count = 0
if args_cli.collect_demos:
    os.makedirs(args_cli.collect_demos, exist_ok=True)
    print(f"[DECOUPLED] Collecting successful demonstrations to {args_cli.collect_demos}", flush=True)

# Per-env grasp state machine (2026-09-15, after finding the gripper never physically
# finishes closing before the arm drifts on): the earlier pure-reactive heuristic
# ("close whenever currently within threshold") caught the gripper mid-open (mean -0.96
# out of -1.5 open/+1.5 closed) at each env's own closest approach -- the gripper motor
# simply needs more than one step to close, and the continuously-re-targeted IK doesn't
# hold still long enough for it to catch up. Matches the reference scripted controller's
# own explicit phase structure (lerobot_mujoco_sim/controllers/scripted_fsm_controller.py:
# "grip" phase holds position with a fixed timeout while closing) -- once within
# threshold, LOCK the IK target at the current ee position for a fixed dwell window while
# closing, instead of continuing to chase the object's live position every step.
PHASE_APPROACH, PHASE_DWELL, PHASE_LIFT = 0, 1, 2
DWELL_STEPS = 30
LIFT_HEIGHT = 0.10
phase = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
phase_counter = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
locked_target = torch.zeros(args_cli.num_envs, 3, device=device)
best_contact_force = torch.zeros(args_cli.num_envs, device=device)
best_local_offset = torch.zeros(args_cli.num_envs, 3, device=device)

# Scripted attach (2026-09-15), after the measured 2.6cm mesh-offset correction and a
# curriculum-style object-size increase both failed to produce a single successful lift
# via pure friction-based grasping (contact rate improved to 47-50% but stayed incidental,
# never a sustained two-sided grip). This is a documented, legitimate fallback technique
# in the RL-pick-and-place literature specifically for this class of hard-mechanics
# problem -- e.g. "The Task Decomposition and Dedicated Reward-System-Based RL Algorithm
# for Pick-and-Place" (Biomimetics 2023) scripts the grasp-holding step directly
# ("restricts the actions of all joints to 0... maintaining the grasping state"),
# achieving 93.2% success this way, rather than relying on friction/contact dynamics for
# the hold itself. AiNex's single-DOF gripper (a simple open/close revolute joint, not a
# proper two-finger pincer) may simply not be mechanically capable of a genuine friction
# grip in this physics engine regardless of positioning -- this tests whether the REST of
# the architecture (locomotion stability, precise reach, correctly-timed dwell/lift) is
# sound by removing the grasp-holding mechanics as the one remaining unknown.
attached = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
attach_offset = torch.zeros(args_cli.num_envs, 3, device=device)
dwell_max_contact = torch.zeros(args_cli.num_envs, device=device)

print(f"[DECOUPLED] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        policy_actions = policy(mask_arm_from_obs(obs))

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()
        # GEOMETRY FIX (2026-09-15, after finding the gripper closes on empty air despite
        # reaching within 5cm): measured directly via inspect_gripper_geometry.py -- the
        # l_gripper_link's own physx origin sits ~2.6cm away from its actual visual/
        # collision mesh center (local-frame offset [-0.0192, 0.0185, -0.0040], converted
        # from a world-frame USD bounding-box query at the reset pose so it stays valid as
        # the arm reorients). IK was targeting the object with the LINK ORIGIN, not the
        # mesh's actual center -- correcting so the true geometric center lands on the
        # object instead.
        GRIPPER_MESH_OFFSET_LOCAL = torch.tensor([-0.0192, 0.0185, -0.0040], device=device)
        mesh_offset_world = math_utils.quat_apply(ee_quat, GRIPPER_MESH_OFFSET_LOCAL.expand(args_cli.num_envs, 3))
        ee_mesh_center = ee_pos + mesh_offset_world
        ee_obj_dist_live = torch.norm(obj_pos - ee_mesh_center, dim=1)

        entering_dwell = (phase == PHASE_APPROACH) & (ee_obj_dist_live < args_cli.grasp_threshold)
        locked_target[entering_dwell] = ee_pos[entering_dwell].clone()
        phase[entering_dwell] = PHASE_DWELL
        phase_counter[entering_dwell] = 0
        dwell_max_contact[entering_dwell] = 0.0

        # Track the max contact force seen at any point DURING dwell (not just the exact
        # instant dwell completes) -- the gripper can briefly lose/regain contact due to
        # settling, so a single-instant check right at the timeout would miss genuine
        # contact that happened moments earlier in the same dwell window.
        gforce_now = torch.sum(torch.norm(contact_sensor.data.net_forces_w[:, gripper_body_ids], dim=-1), dim=-1)
        in_dwell = phase == PHASE_DWELL
        dwell_max_contact[in_dwell] = torch.maximum(dwell_max_contact[in_dwell], gforce_now[in_dwell])

        dwell_done = (phase == PHASE_DWELL) & (phase_counter >= DWELL_STEPS)
        # CONTACT-VERIFIED attach (refinement after the first breakthrough run showed only
        # 12.5% success): only attach envs whose dwell window registered genuine contact
        # force at some point -- attaching unconditionally on dwell-timeout alone (the
        # first version) let some envs "attach to empty air" just like the pure-physics
        # grasp attempts did, since dwell completing is necessary but not sufficient
        # evidence of real contact.
        genuine_grasp = dwell_done & (dwell_max_contact > 1.0)
        failed_grasp = dwell_done & ~genuine_grasp
        phase[genuine_grasp] = PHASE_LIFT
        attached[genuine_grasp] = True
        attach_offset[genuine_grasp] = (obj.data.root_pos_w[genuine_grasp] - ee_pos[genuine_grasp]).clone()
        # No genuine contact after a full dwell window -- retry the approach rather than
        # wasting the rest of the episode lifting nothing.
        phase[failed_grasp] = PHASE_APPROACH

        # During approach, aim the LINK ORIGIN at (object - mesh_offset) so the actual mesh
        # center -- not the link's raw origin -- converges on the object.
        target_pos = torch.where(
            phase.unsqueeze(-1) == PHASE_APPROACH,
            obj_pos - mesh_offset_world,
            torch.where(
                phase.unsqueeze(-1) == PHASE_DWELL,
                locked_target,
                locked_target + torch.tensor([0.0, 0.0, LIFT_HEIGHT], device=device),
            ),
        )
        phase_counter += 1
        gripper_closed_phase = phase != PHASE_APPROACH
        if phase[0] == PHASE_DWELL and phase_counter[0] % 10 == 0:
            print(f"[DECOUPLED] env0 dwell tick={phase_counter[0].item()} "
                  f"gripper_pos={robot.data.joint_pos[0, gripper_joint_ids].item():.4f} "
                  f"gripper_force={contact_sensor.data.net_forces_w[0, gripper_body_ids].norm().item():.4f}N",
                  flush=True)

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

        ee_obj_dist = ee_obj_dist_live
        # gripper joint: -1.5 (open) to +1.5 (closed), per arm_poses.py's own named poses.
        # Closed for the whole dwell+lift phase (not just the instant within threshold) so
        # the gripper motor has the full dwell window to actually reach closed, per the
        # phase-machine rationale above.
        gripper_target = gripper_closed_phase.float() * 1.5 + (~gripper_closed_phase).float() * (-1.5)

        final_actions = policy_actions.clone()
        arm_action = (arm_joint_pos_des - default_joint_pos[:, arm_joint_ids]) / ACTION_SCALE
        gripper_action = (
            gripper_target.unsqueeze(-1) - default_joint_pos[:, gripper_joint_ids]
        ) / ACTION_SCALE
        final_actions[:, arm_action_idx] = arm_action
        final_actions[:, gripper_action_idx] = gripper_action

        if args_cli.collect_demos:
            # obs is a TensorDict (RSL-RL's multi-observation-group format) -- extract the
            # raw "policy" tensor so saved demos hold plain tensors, directly usable for
            # imitation learning without a tensordict dependency.
            obs_policy_cpu = (obs["policy"] if hasattr(obs, "keys") else obs).cpu()
            action_cpu = final_actions.cpu()
            for e in range(args_cli.num_envs):
                demo_buffers[e].append((obs_policy_cpu[e].clone(), action_cpu[e].clone()))

        obs, _, dones, _ = wrapped_env.step(final_actions)

        # Scripted attach: for envs that just completed a real dwell (gripper closed near
        # the object), rigidly carry the object with the gripper's current position for as
        # long as it stays attached, rather than relying on friction/contact to hold it.
        if attached.any():
            attach_ids = attached.nonzero(as_tuple=True)[0]
            new_obj_pos = robot.data.body_pos_w[attach_ids, ee_body_idx] + attach_offset[attach_ids]
            new_obj_quat = obj.data.root_quat_w[attach_ids]
            obj.write_root_pose_to_sim(torch.cat([new_obj_pos, new_obj_quat], dim=-1), env_ids=attach_ids)
            obj.write_root_velocity_to_sim(torch.zeros(len(attach_ids), 6, device=device), env_ids=attach_ids)

        if args_cli.collect_demos:
            episode_had_lift |= obj.data.root_pos_w[:, 2] > 0.33

        # Reset the grasp state machine for envs whose episode just ended.
        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            phase[done_ids] = PHASE_APPROACH
            phase_counter[done_ids] = 0
            attached[done_ids] = False

            if args_cli.collect_demos:
                for e in done_ids.tolist():
                    if episode_had_lift[e] and len(demo_buffers[e]) > 0:
                        obs_traj = torch.stack([o for o, a in demo_buffers[e]])
                        action_traj = torch.stack([a for o, a in demo_buffers[e]])
                        torch.save(
                            {"obs": obs_traj, "actions": action_traj},
                            os.path.join(args_cli.collect_demos, f"demo_{saved_demo_count:05d}.pt"),
                        )
                        saved_demo_count += 1
                    demo_buffers[e] = []
                episode_had_lift[done_ids] = False

        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        obj_heights.append(obj.data.root_pos_w[:, 2].clone().cpu())
        ee_obj_dists.append(ee_obj_dist.clone().cpu())
        gripper_joint_positions.append(robot.data.joint_pos[:, gripper_joint_ids].squeeze(-1).clone().cpu())
        gforce = contact_sensor.data.net_forces_w[:, gripper_body_ids]
        gripper_force_now = torch.sum(torch.norm(gforce, dim=-1), dim=-1)
        gripper_contact_forces.append(gripper_force_now.clone().cpu())

        # Track, per env, the local-frame offset from l_gripper_link's origin to the
        # object at the moment of that env's OWN highest-ever contact force -- this
        # measures where genuine contact actually happens relative to the tracked frame,
        # to correct the IK target/reach-reward frame that both this script and every
        # round 1-3 RL reward used (the link's raw origin, which the dwell-phase tracing
        # showed the gripper can close on without ever touching the object).
        better = gripper_force_now > best_contact_force
        if better.any():
            best_contact_force[better] = gripper_force_now[better]
            obj_local = math_utils.quat_apply_inverse(
                ee_quat[better], obj_pos[better] - ee_pos[better]
            )
            best_local_offset[better] = obj_local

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
gripper_joint_positions = torch.stack(gripper_joint_positions)
gripper_contact_forces = torch.stack(gripper_contact_forces)

# At each env's own closest approach, what was the gripper doing?
closest_step = ee_obj_dists.argmin(dim=0)  # [num_envs]
env_idx = torch.arange(ee_obj_dists.shape[1])
gripper_pos_at_closest = gripper_joint_positions[closest_step, env_idx]
gripper_force_at_closest = gripper_contact_forces[closest_step, env_idx]
print(f"\n[DECOUPLED] At each env's closest approach: gripper_pos mean={gripper_pos_at_closest.mean():.4f}"
      f" (range -1.5 open/+1.5 closed), gripper_contact_force mean={gripper_force_at_closest.mean():.4f}N", flush=True)
print(f"Max gripper contact force observed anywhere: {gripper_contact_forces.max():.4f}N", flush=True)
print(f"Fraction of all steps with gripper contact force > 0.5N: "
      f"{(gripper_contact_forces > 0.5).float().mean()*100:.2f}%", flush=True)

envs_with_real_contact = best_contact_force > 1.0
print(f"\n[DECOUPLED] Envs with a genuine contact event (>1N) at some point: "
      f"{envs_with_real_contact.float().mean()*100:.1f}% ({int(envs_with_real_contact.sum())}/{args_cli.num_envs})",
      flush=True)
if envs_with_real_contact.any():
    offsets = best_local_offset[envs_with_real_contact]
    print(f"Measured local-frame offset (l_gripper_link origin -> object at moment of "
          f"highest contact), mean over {int(envs_with_real_contact.sum())} envs: "
          f"x={offsets[:, 0].mean():.4f}  y={offsets[:, 1].mean():.4f}  z={offsets[:, 2].mean():.4f}"
          f"  (std: x={offsets[:, 0].std():.4f} y={offsets[:, 1].std():.4f} z={offsets[:, 2].std():.4f})",
          flush=True)

print("\n[DECOUPLED] === Results over rollout ===", flush=True)
print(f"Root height     -- mean: {heights.mean():.4f}  std: {heights.std():.4f}", flush=True)
print(f"Object height   -- mean: {obj_heights.mean():.4f}  max: {obj_heights.max():.4f}"
      f"  start: {obj_heights[0].mean():.4f}", flush=True)
print(f"EE-object dist  -- mean: {ee_obj_dists.mean():.4f}  min: {ee_obj_dists.min():.4f}"
      f"  p10: {ee_obj_dists.flatten().kthvalue(int(0.1*ee_obj_dists.numel())).values:.4f}", flush=True)

# Fixed absolute threshold (0.30m resting height, confirmed via done-event logging to be
# what the object always resets to) rather than each env's own obj_heights[0], since a
# mid-rollout reset would otherwise use a stale pre-reset reference.
lifted = (obj_heights > 0.33).any(dim=0)
print(f"Envs with object lifted >3cm above its own start height at any point:"
      f" {lifted.float().mean()*100:.2f}%  ({int(lifted.sum())}/{args_cli.num_envs})", flush=True)

fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell (root height < 0.15m) at any point: {fell.float().mean()*100:.2f}%", flush=True)

# Sanity check (2026-09-21): "lifted at any point" alone can't distinguish a genuine
# controlled lift from the object briefly flying above 0.33m as physics-engine noise
# while the robot topples over with it rigidly attached to a swinging arm. Require the
# root to also be reasonably upright (>0.20m, well above the 0.15m fall threshold) at
# the SAME timestep the object peaked, as a joint "genuine lift" criterion.
above_thresh = obj_heights > 0.33
upright_at_lift = above_thresh & (heights > 0.20)
genuine_lift = upright_at_lift.any(dim=0)
print(f"Envs with a GENUINE lift (object >3cm AND robot upright >0.20m at that same "
      f"step): {genuine_lift.float().mean()*100:.2f}% ({int(genuine_lift.sum())}/{args_cli.num_envs})",
      flush=True)

if args_cli.collect_demos:
    print(f"\n[DECOUPLED] Saved {saved_demo_count} successful demonstration trajectories "
          f"to {args_cli.collect_demos}", flush=True)

env.close()
simulation_app.close()
