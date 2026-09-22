"""Collects full 20-joint demonstrations from LeRobot's best-known pick-and-place
controller (frozen locomotion legs/head + scripted-IK right-arm reach, per
pickplace_lerobot_decoupled_rollout.py's 2026-09-21/22 tuning: controller_mode=chase,
ik_lambda=0.2, ~80% ever-reach but only ~15.5% sustained close+upright) -- the first
ACT/imitation-learning attempt for LeRobot, mirroring the AiNex bootstrap pipeline
(pickplace_act_collect_demos.py) that took AiNex from a weak scripted baseline to a
much stronger ACT-driven controller.

LeRobot has NO gripper hardware (reach-only success, no attach/lift step, per the
user's 2026-09-21 decision) -- so unlike AiNex's "genuine lift" filter, the demo
filter here is SUSTAINED reach quality: keep only episodes where the forearm was
close+upright for at least `--min_sustained_frac` of the episode's own length, not
just "touched the threshold once." This matters more here than for AiNex, because
without a scripted attach there's nothing to lock a momentary success in place --
close-then-drift-away episodes are common (identified bottleneck: ~80% ever-reach vs
~15.5% sustained) and would be bad demonstrations of what we actually want ACT to
learn (holding position, not just briefly touching it).

Records the FULL 20-dim action (legs/head from the frozen locomotion policy + right
arm from scripted IK) against the UNMASKED observation the real controller actually
saw, exactly as AiNex's own collection script does for its 24-dim action space.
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
parser.add_argument("--reach_threshold", type=float, default=0.08)
parser.add_argument("--ik_lambda", type=float, default=0.2)
parser.add_argument("--controller_mode", type=str, default="chase", choices=["chase", "dwell_lock"])
parser.add_argument("--min_sustained_frac", type=float, default=0.20,
                     help="Only save an episode's trajectory as a demo if close+upright "
                          "held for at least this fraction of ITS OWN steps. Set above the "
                          "known ~15.5% whole-population average (which includes envs that "
                          "never got close at all) so demos are drawn from genuinely "
                          "above-average sustained-reach behavior, not just any contact.")
parser.add_argument("--out_dir", type=str, default="demos/pickplace_lerobot_ik_v1")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

env = gym.make(args_cli.task, cfg=env_cfg)
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
locomotion_policy = runner.get_inference_policy(device=wrapped_env.unwrapped.device)
print(f"[COLLECT] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
device = wrapped_env.unwrapped.device

all_joint_ids, all_joint_names = robot.find_joints([".*"])
arm_joint_ids, arm_joint_names = robot.find_joints(
    ["shoulder1_right", "shoulder2_right", "shoulder3_right", "elbow_right"]
)
ee_body_ids, ee_body_names = robot.find_bodies(["forarm_subassembly"])
ee_body_idx = ee_body_ids[0]
print(f"[COLLECT] arm_joint_ids: {arm_joint_ids} ({arm_joint_names})", flush=True)
print(f"[COLLECT] ee_body_idx: {ee_body_idx} ({ee_body_names})", flush=True)

arm_action_idx = [all_joint_ids.index(j) for j in arm_joint_ids]

ik_cfg = DifferentialIKControllerCfg(command_type="position", use_relative_mode=False, ik_method="dls",
                                      ik_params={"lambda_val": args_cli.ik_lambda})
ik_controller = DifferentialIKController(cfg=ik_cfg, num_envs=args_cli.num_envs, device=device)

jacobi_arm_joint_ids = [i + 6 for i in arm_joint_ids]
ACTION_SCALE = 0.5

default_joint_pos = robot.data.default_joint_pos.clone()

def mask_arm_from_obs(obs_tensor):
    masked = obs_tensor.clone()
    for idx in arm_action_idx:
        masked[:, 12 + idx] = 0.0
        masked[:, 32 + idx] = 0.0
        masked[:, 52 + idx] = 0.0
    return masked

def masked_obs_dict(obs_td, obs_plain_tensor):
    masked_dict = obs_td.clone() if hasattr(obs_td, "clone") else obs_td.copy()
    masked_dict["policy"] = mask_arm_from_obs(obs_plain_tensor)
    return masked_dict

os.makedirs(args_cli.out_dir, exist_ok=True)
demo_buffers = [[] for _ in range(args_cli.num_envs)]
sustained_count = torch.zeros(args_cli.num_envs, device=device)
saved_demo_count = 0

PHASE_APPROACH, PHASE_LOCK = 0, 1
phase = torch.zeros(args_cli.num_envs, dtype=torch.long, device=device)
locked_target = torch.zeros(args_cli.num_envs, 3, device=device)

obs = wrapped_env.get_observations()
obs_plain = obs["policy"] if hasattr(obs, "keys") else obs

print(f"[COLLECT] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs "
      f"(controller_mode={args_cli.controller_mode}, ik_lambda={args_cli.ik_lambda}), "
      f"saving full 20-dim (obs, action) demos to {args_cli.out_dir}...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        policy_actions = locomotion_policy(masked_obs_dict(obs, obs_plain))

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()

        if args_cli.controller_mode == "dwell_lock":
            ee_obj_dist_pre = torch.norm(obj_pos - ee_pos, dim=1)
            entering_lock = (phase == PHASE_APPROACH) & (ee_obj_dist_pre < args_cli.reach_threshold)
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
        MAX_ARM_DQ = 0.08
        arm_delta = torch.clamp(arm_joint_pos_des_raw - arm_joint_pos_curr, min=-MAX_ARM_DQ, max=MAX_ARM_DQ)
        arm_joint_pos_des = arm_joint_pos_curr + arm_delta

        final_actions = policy_actions.clone()
        arm_action = (arm_joint_pos_des - default_joint_pos[:, arm_joint_ids]) / ACTION_SCALE
        final_actions[:, arm_action_idx] = arm_action

        # Record the FULL 20-dim action against the UNMASKED obs the real controller saw.
        obs_policy_cpu = obs_plain.cpu()
        action_cpu = final_actions.cpu()
        for e in range(args_cli.num_envs):
            demo_buffers[e].append((obs_policy_cpu[e].clone(), action_cpu[e].clone()))

        obs, _, dones, _ = wrapped_env.step(final_actions)
        obs_plain = obs["policy"] if hasattr(obs, "keys") else obs

        ee_pos_post = robot.data.body_pos_w[:, ee_body_idx]
        obj_pos_post = obj.data.root_pos_w
        ee_obj_dist_post = torch.norm(obj_pos_post - ee_pos_post, dim=1)
        root_h_post = robot.data.root_pos_w[:, 2]
        sustained_count += ((ee_obj_dist_post < args_cli.reach_threshold) & (root_h_post > 0.20)).float()

        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            phase[done_ids] = PHASE_APPROACH
            for e in done_ids.tolist():
                ep_len = len(demo_buffers[e])
                if ep_len > 0 and (sustained_count[e] / ep_len) >= args_cli.min_sustained_frac:
                    obs_traj = torch.stack([o for o, a in demo_buffers[e]])
                    action_traj = torch.stack([a for o, a in demo_buffers[e]])
                    torch.save(
                        {"obs": obs_traj, "actions": action_traj},
                        os.path.join(args_cli.out_dir, f"demo_{saved_demo_count:05d}.pt"),
                    )
                    saved_demo_count += 1
                demo_buffers[e] = []
            sustained_count[done_ids] = 0.0

        if i % 100 == 0:
            print(f"[COLLECT] step {i}  mean_ee_obj_dist={ee_obj_dist_post.mean():.4f}  "
                  f"demos_saved={saved_demo_count}", flush=True)

print(f"\n[COLLECT] Done. Saved {saved_demo_count} sustained-reach demos "
      f"({sum(len(v) for v in demo_buffers)} steps still buffered in unfinished episodes, discarded) "
      f"to {args_cli.out_dir}", flush=True)

env.close()
simulation_app.close()
