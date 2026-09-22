"""Evaluates an ACT pick-and-place policy for LeRobot (reach-only, no gripper -- per
the user's 2026-09-21 decision, success is the forearm getting close to the object AND
staying close while upright, no attach/lift step). Mirrors eval_act_pickplace.py's own
dual-mode structure:

  - HYBRID (--locomotion_checkpoint given): frozen locomotion legs/head + ACT-driven
    right arm (4 joints), analogous to the scripted-IK decoupled controller but with
    the arm now driven by a learned policy instead of classical IK.
  - PURE END-TO-END (--locomotion_checkpoint omitted): the ACT model's own full
    20-dim output drives every joint directly, no frozen locomotion policy at all.

Uses the SAME unchanged success metric as pickplace_lerobot_decoupled_rollout.py:
close_and_upright = (ee_obj_dist < reach_threshold) & (root_h > 0.20), reporting both
"ever reached" and "sustained fraction of the whole rollout" (the metric that matters
more here than for AiNex, since there's no scripted attach to lock in a momentary
success).
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-PickPlace-v0")
parser.add_argument("--act_policy", type=str, required=True)
parser.add_argument("--locomotion_checkpoint", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--reach_threshold", type=float, default=0.08)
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
from train_act_pickplace import ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.act_policy, weights_only=False)
policy = ACTPolicy(ckpt["obs_dim"], ckpt["history_len"], ckpt["chunk_size"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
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

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

all_joint_ids, all_joint_names = robot.find_joints([".*"])
arm_joint_ids, arm_joint_names = robot.find_joints(
    ["shoulder1_right", "shoulder2_right", "shoulder3_right", "elbow_right"]
)
arm_action_idx = [all_joint_ids.index(j) for j in arm_joint_ids]
ee_body_ids, ee_body_names = robot.find_bodies(["forarm_subassembly"])
ee_body_idx = ee_body_ids[0]

def mask_arm_from_obs(obs_tensor):
    masked = obs_tensor.clone()
    for idx in arm_action_idx:
        masked[:, 12 + idx] = 0.0
        masked[:, 32 + idx] = 0.0
        masked[:, 52 + idx] = 0.0
    return masked

if use_hybrid:
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.locomotion_checkpoint)
    locomotion_policy = runner.get_inference_policy(device=device)
    print(f"[ACT-EVAL] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)
    obs_dict = wrapped_env.get_observations()
else:
    print("[ACT-EVAL] Pure end-to-end mode: no frozen locomotion policy, "
          "ACT drives all 20 joints directly.", flush=True)
    obs_dict, _ = env.reset()

obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)
ensemble_buffer = torch.zeros(args_cli.num_envs, chunk_size, ckpt["action_dim"], device=device)
ensemble_counts = torch.zeros(args_cli.num_envs, chunk_size, 1, device=device)

heights, ee_obj_dists = [], []
print(f"[ACT-EVAL] Rolling out {args_cli.steps} steps (use_hybrid={use_hybrid})...", flush=True)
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
            masked_dict["policy"] = mask_arm_from_obs(obs_plain)
            actions = locomotion_policy(masked_dict)
            actions[:, arm_action_idx] = curr_action[:, arm_action_idx]
            obs_dict, _, dones, _ = wrapped_env.step(actions)
        else:
            obs_dict, _, terminated, truncated, _ = env.step(curr_action)
            dones = terminated | truncated

        obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
        history_buffer = torch.cat([history_buffer[:, 1:, :], obs_plain.unsqueeze(1)], dim=1)

        if len(dones.nonzero(as_tuple=True)[0]) > 0:
            done_ids = dones.nonzero(as_tuple=True)[0]
            ensemble_buffer[done_ids] = 0.0
            ensemble_counts[done_ids] = 0.0

        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w
        ee_obj_dist = torch.norm(obj_pos - ee_pos, dim=1)
        root_h = robot.data.root_pos_w[:, 2]
        heights.append(root_h.clone().cpu())
        ee_obj_dists.append(ee_obj_dist.clone().cpu())

        if i % 100 == 0:
            print(f"[ACT-EVAL] step {i}  mean_ee_obj_dist={ee_obj_dist.mean():.4f}  "
                  f"mean_root_h={root_h.mean():.4f}", flush=True)

heights = torch.stack(heights)
ee_obj_dists = torch.stack(ee_obj_dists)

print("\n[ACT-EVAL] === Results (reach-only) ===", flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

close_and_upright = (ee_obj_dists < args_cli.reach_threshold) & (heights > 0.20)
ever_close = close_and_upright.any(dim=0)
frac_close = close_and_upright.float().mean(dim=0)
print(f"Envs that ever reached within {args_cli.reach_threshold}m while upright: "
      f"{ever_close.float().mean()*100:.2f}% ({int(ever_close.sum())}/{args_cli.num_envs})", flush=True)
print(f"Mean fraction of the WHOLE rollout spent close+upright (sustained-reach quality): "
      f"{frac_close.mean()*100:.2f}%", flush=True)
if ever_close.any():
    print(f"Among envs that ever got close: mean fraction of rollout close+upright: "
          f"{frac_close[ever_close].mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
