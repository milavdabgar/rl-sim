"""Evaluates the Action Chunking (ACT) pick-and-place policy."""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--act_policy", type=str, default="demos/pickplace_act_policy.pt")
parser.add_argument("--locomotion_checkpoint", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=800)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch.nn as nn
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
arm_only = ckpt.get("arm_only", False)
arm_gripper_idx = ckpt.get("arm_gripper_idx", None)
history_len = ckpt["history_len"]
chunk_size = ckpt["chunk_size"]

print(f"[ACT-EVAL] Loaded ACT policy from {args_cli.act_policy} (val_loss={ckpt['val_loss']:.6f}, "
      f"trained to epoch {ckpt['epoch']}, chunk_size={chunk_size})", flush=True)

use_hybrid = args_cli.locomotion_checkpoint is not None
if use_hybrid:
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
    obs_dict = wrapped_env.get_observations()
else:
    obs_dict, _ = env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
from rollout_recorder import RolloutRecorder  # opt-in (ROLLOUT_LOG=...) pose log for replay videos
rec = RolloutRecorder(env.unwrapped, objects=("object", "object_platform"))

ee_body_ids, ee_body_names = robot.find_bodies(["l_gripper_link"])
ee_body_idx = ee_body_ids[0]
try:
    contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
    gripper_body_ids, _ = contact_sensor.find_bodies(["l_gripper_link"])
except KeyError:
    contact_sensor = None

import isaaclab.utils.math as math_utils
attached = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=device)
attach_offset = torch.zeros(args_cli.num_envs, 3, device=device)
dwell_max_contact = torch.zeros(args_cli.num_envs, device=device)

def mask_arm_from_obs(obs_tensor, idx_list):
    masked = obs_tensor.clone()
    for idx in idx_list:
        masked[:, 12 + idx] = 0.0
        masked[:, 36 + idx] = 0.0
        masked[:, 60 + idx] = 0.0
    return masked

obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
# Initialize history
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)

# Temporal ensembling buffer: [num_envs, chunk_size, action_dim]
ensemble_buffer = torch.zeros(args_cli.num_envs, chunk_size, ckpt["action_dim"], device=device)
# Keep track of how many predictions have been added for each step to compute average
ensemble_counts = torch.zeros(args_cli.num_envs, chunk_size, 1, device=device)

heights, obj_heights = [], []
print(f"[ACT-EVAL] Rolling out {args_cli.steps} steps...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        flat_hist = history_buffer.view(args_cli.num_envs, -1)
        
        # Predict chunk: [num_envs, chunk_size, action_dim]
        pred_chunk = policy(flat_hist)
        
        # Accumulate predictions for overlapping chunks (Temporal Ensembling)
        # We optionally weight recent predictions more heavily, but average is standard ALOHA
        ensemble_buffer += pred_chunk
        ensemble_counts += 1.0
        
        # The current action to execute is the average of predictions for the current step (index 0)
        curr_action = ensemble_buffer[:, 0, :] / ensemble_counts[:, 0, :]
        
        # Shift buffers left
        ensemble_buffer = torch.roll(ensemble_buffer, shifts=-1, dims=1)
        ensemble_counts = torch.roll(ensemble_counts, shifts=-1, dims=1)
        # Clear the oldest step which is now at the end
        ensemble_buffer[:, -1, :] = 0.0
        ensemble_counts[:, -1, :] = 0.0

        if use_hybrid:
            masked_dict = obs_dict.clone() if hasattr(obs_dict, "clone") else obs_dict.copy()
            masked_dict["policy"] = mask_arm_from_obs(obs_plain, arm_gripper_idx)
            actions = locomotion_policy(masked_dict)
            actions[:, arm_gripper_idx] = curr_action[:, arm_gripper_idx] if curr_action.shape[1] == 24 else curr_action
            obs_dict, _, dones, _ = wrapped_env.step(actions)
        else:
            obs_dict, _, terminated, truncated, _ = env.step(curr_action)
            dones = terminated | truncated

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()

        GRIPPER_MESH_OFFSET_LOCAL = torch.tensor([-0.0192, 0.0185, -0.0040], device=device)
        mesh_offset_world = math_utils.quat_apply(ee_quat, GRIPPER_MESH_OFFSET_LOCAL.expand(args_cli.num_envs, 3))
        ee_obj_dist = torch.norm(ee_pos + mesh_offset_world - obj_pos, dim=-1)
        rec.step(ee_obj_dist=ee_obj_dist)

        if contact_sensor is not None:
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

        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            attached[done_ids] = False
            # Also clear ensemble history for done envs to prevent stale actions
            ensemble_buffer[done_ids] = 0.0
            ensemble_counts[done_ids] = 0.0
            # History buffer will just naturally flush as new obs come in, or we can explicitly clear it
            
        obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
        history_buffer = torch.cat([history_buffer[:, 1:, :], obs_plain.unsqueeze(1)], dim=1)
        
        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        obj_heights.append(obj.data.root_pos_w[:, 2].clone().cpu())
        if i % 100 == 0:
            print(f"[ACT-EVAL] step {i}  mean_obj_h={obj.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)
obj_heights = torch.stack(obj_heights)

print("\n[ACT-EVAL] === Results ===", flush=True)
lifted = (obj_heights > 0.33).any(dim=0)
print(f"Envs with object lifted >3cm at any point: {lifted.float().mean()*100:.2f}% "
      f"({int(lifted.sum())}/{args_cli.num_envs})", flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

# Sanity check (2026-09-21): "lifted at any point" alone can't distinguish a genuine
# controlled lift from the object briefly flying above 0.33m as physics-engine noise
# while the robot topples over with it rigidly attached to a swinging arm. Require the
# root to also be reasonably upright (>0.20m, well above the 0.15m fall threshold) at
# the SAME timestep the object peaked, as a joint "genuine lift" criterion.
above_thresh = obj_heights > 0.33
upright_at_lift = above_thresh & (heights > 0.20)
genuine_lift = upright_at_lift.any(dim=0)
rec.save(genuine_lift=genuine_lift)
print(f"Envs with a GENUINE lift (object >3cm AND robot upright >0.20m at that same "
      f"step): {genuine_lift.float().mean()*100:.2f}% ({int(genuine_lift.sum())}/{args_cli.num_envs})",
      flush=True)

env.close()
simulation_app.close()
