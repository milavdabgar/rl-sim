"""Collects full-24-joint demonstrations from the verified pick-and-place pipeline, in
either of two source modes:

  - HYBRID (--locomotion_checkpoint given): frozen locomotion legs + ACT-driven
    arm/gripper + scripted contact-force attach, per eval_act_pickplace.py's
    2026-09-21 verification (~70-78% genuine-lift rate across v1-v3, clearly beating
    the scripted-IK baseline's ~35-53%).
  - PURE END-TO-END (--locomotion_checkpoint omitted): the ACT model's own full
    24-dim output drives every joint directly (no frozen locomotion policy at all),
    mirroring eval_act_pickplace.py's own use_hybrid=False code path. Added
    2026-09-22 for the v4 bootstrap round: v1-v3 all collected demos in hybrid mode
    off a FIXED frozen locomotion policy, which only ever sharpens arm/gripper
    imitation (the demonstrated legs never change round to round) -- v3's hybrid
    score kept climbing (78.12%) while its end-to-end score regressed (63.67%),
    consistent with leg-imitation quality never actually improving. Collecting demos
    from the current-best END-TO-END model's own genuine-lift rollouts instead is a
    self-distillation attempt to target leg-imitation quality specifically.

Purpose: the earlier naive-BC end-to-end distillation attempt (train_bc_pickplace.py)
failed at 0% because a single-step MSE policy can't recover from small deviations
(the well-known distribution-shift failure mode of naive BC). ACT's temporal chunking
is the documented fix for exactly this failure mode. This script collects demos of the
FULL 24-dim action, not just the arm/gripper subset the original ACT model itself
was trained on, so a NEW end-to-end ACT model can be trained to imitate the whole body
at once and evaluated with no frozen locomotion policy at inference time at all --
testing whether ACT succeeds where naive BC failed at controlling legs+arm jointly.

Only trajectories with a GENUINE lift (object >3cm above rest AND robot upright >0.20m
at that same step -- the stricter joint metric added 2026-09-21, not the raw "at any
point" metric that can count a falling robot's swinging arm as a false success) are
saved, so the new dataset isn't polluted with chaos-driven false positives.
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--act_policy", type=str, default="demos/pickplace_act_h10_c25.pt")
parser.add_argument("--locomotion_checkpoint", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=800)
parser.add_argument("--out_dir", type=str, default="demos/pickplace_ainex_full_e2e")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from train_act_pickplace import ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.act_policy, weights_only=False)
policy = ACTPolicy(ckpt["obs_dim"], ckpt["history_len"], ckpt["chunk_size"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
arm_gripper_idx = ckpt.get("arm_gripper_idx", None)
history_len = ckpt["history_len"]
chunk_size = ckpt["chunk_size"]

print(f"[COLLECT] Loaded ACT policy from {args_cli.act_policy} (val_loss={ckpt['val_loss']:.6f})", flush=True)

use_hybrid = args_cli.locomotion_checkpoint is not None
if use_hybrid:
    assert arm_gripper_idx is not None, "checkpoint is missing arm_gripper_idx metadata"
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)

if use_hybrid:
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.locomotion_checkpoint)
    locomotion_policy = runner.get_inference_policy(device=device)
    print(f"[COLLECT] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)
    obs_dict = wrapped_env.get_observations()
else:
    print("[COLLECT] Pure end-to-end mode: no frozen locomotion policy, "
          "ACT drives all 24 joints directly.", flush=True)
    obs_dict, _ = env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

ee_body_ids, ee_body_names = robot.find_bodies(["l_gripper_link"])
ee_body_idx = ee_body_ids[0]
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
gripper_body_ids, _ = contact_sensor.find_bodies(["l_gripper_link"])

import isaaclab.utils.math as math_utils
attached = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
attach_offset = torch.zeros(args_cli.num_envs, 3, device=device)
dwell_max_contact = torch.zeros(args_cli.num_envs, device=device)
episode_had_genuine_lift = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)

def mask_arm_from_obs(obs_tensor, idx_list):
    masked = obs_tensor.clone()
    for idx in idx_list:
        masked[:, 12 + idx] = 0.0
        masked[:, 36 + idx] = 0.0
        masked[:, 60 + idx] = 0.0
    return masked

os.makedirs(args_cli.out_dir, exist_ok=True)
demo_buffers = [[] for _ in range(args_cli.num_envs)]
saved_demo_count = 0

obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)
ensemble_buffer = torch.zeros(args_cli.num_envs, chunk_size, ckpt["action_dim"], device=device)
ensemble_counts = torch.zeros(args_cli.num_envs, chunk_size, 1, device=device)

print(f"[COLLECT] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs, "
      f"saving full 24-dim (obs, action) demos to {args_cli.out_dir}...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        flat_hist = history_buffer.view(args_cli.num_envs, -1)
        pred_chunk = policy(flat_hist)
        ensemble_buffer += pred_chunk
        ensemble_counts += 1.0
        curr_action = ensemble_buffer[:, 0, :] / ensemble_counts[:, 0, :]
        ensemble_buffer = torch.roll(ensemble_buffer, shifts=-1, dims=1)
        ensemble_counts = torch.roll(ensemble_counts, shifts=-1, dims=1)
        ensemble_buffer[:, -1, :] = 0.0
        ensemble_counts[:, -1, :] = 0.0

        if use_hybrid:
            masked_dict = obs_dict.clone() if hasattr(obs_dict, "clone") else obs_dict.copy()
            masked_dict["policy"] = mask_arm_from_obs(obs_plain, arm_gripper_idx)
            actions = locomotion_policy(masked_dict)
            actions[:, arm_gripper_idx] = curr_action[:, arm_gripper_idx] if curr_action.shape[1] == 24 else curr_action
        else:
            actions = curr_action

        # Record the FULL 24-dim action (either legs from the frozen policy + arm/gripper
        # from ACT, or the ACT model's own direct output in pure e2e mode) against the
        # observation the controller actually saw -- this is what a future end-to-end
        # policy needs to reproduce.
        obs_policy_cpu = obs_plain.cpu()
        action_cpu = actions.cpu()
        for e in range(args_cli.num_envs):
            demo_buffers[e].append((obs_policy_cpu[e].clone(), action_cpu[e].clone()))

        if use_hybrid:
            obs_dict, _, dones, _ = wrapped_env.step(actions)
        else:
            obs_dict, _, terminated, truncated, _ = env.step(actions)
            dones = terminated | truncated

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()
        GRIPPER_MESH_OFFSET_LOCAL = torch.tensor([-0.0192, 0.0185, -0.0040], device=device)
        mesh_offset_world = math_utils.quat_apply(ee_quat, GRIPPER_MESH_OFFSET_LOCAL.expand(args_cli.num_envs, 3))
        ee_obj_dist = torch.norm(ee_pos + mesh_offset_world - obj_pos, dim=-1)

        gripper_force_now = torch.sum(torch.norm(contact_sensor.data.net_forces_w[:, gripper_body_ids], dim=-1), dim=-1)
        near_obj = ee_obj_dist < 0.1
        dwell_max_contact = torch.where(near_obj, torch.maximum(dwell_max_contact, gripper_force_now), torch.zeros_like(dwell_max_contact))
        newly_attached = near_obj & (dwell_max_contact > 1.0) & ~attached
        attached[newly_attached] = True
        attach_offset[newly_attached] = (obj.data.root_pos_w[newly_attached] - ee_pos[newly_attached]).clone()

        if attached.any():
            attach_ids = attached.nonzero(as_tuple=True)[0]
            new_obj_pos = robot.data.body_pos_w[attach_ids, ee_body_idx] + attach_offset[attach_ids]
            new_obj_quat = obj.data.root_quat_w[attach_ids]
            obj.write_root_pose_to_sim(torch.cat([new_obj_pos, new_obj_quat], dim=-1), env_ids=attach_ids)
            obj.write_root_velocity_to_sim(torch.zeros(len(attach_ids), 6, device=device), env_ids=attach_ids)

        root_h = robot.data.root_pos_w[:, 2]
        episode_had_genuine_lift |= (obj.data.root_pos_w[:, 2] > 0.33) & (root_h > 0.20)

        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            attached[done_ids] = False
            ensemble_buffer[done_ids] = 0.0
            ensemble_counts[done_ids] = 0.0
            for e in done_ids.tolist():
                if episode_had_genuine_lift[e] and len(demo_buffers[e]) > 0:
                    obs_traj = torch.stack([o for o, a in demo_buffers[e]])
                    action_traj = torch.stack([a for o, a in demo_buffers[e]])
                    torch.save(
                        {"obs": obs_traj, "actions": action_traj},
                        os.path.join(args_cli.out_dir, f"demo_{saved_demo_count:05d}.pt"),
                    )
                    saved_demo_count += 1
                demo_buffers[e] = []
            episode_had_genuine_lift[done_ids] = False

        obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
        history_buffer = torch.cat([history_buffer[:, 1:, :], obs_plain.unsqueeze(1)], dim=1)

        if i % 100 == 0:
            print(f"[COLLECT] step {i}  mean_obj_h={obj.data.root_pos_w[:, 2].mean():.4f}  "
                  f"demos_saved={saved_demo_count}", flush=True)

print(f"\n[COLLECT] Done. Saved {saved_demo_count} genuine-lift demos "
      f"({sum(len(v) for v in demo_buffers) } steps still buffered in unfinished episodes, discarded) "
      f"to {args_cli.out_dir}", flush=True)

env.close()
simulation_app.close()
