"""Evaluates the behavior-cloned pick-and-place history policy.
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--bc_policy", type=str, default="demos/pickplace_bc_history_policy.pt")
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
from train_bc_history_pickplace import BCHistoryPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.bc_policy, weights_only=False)
policy = BCHistoryPolicy(ckpt["obs_dim"], ckpt["history_len"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
arm_only = ckpt.get("arm_only", False)
arm_gripper_idx = ckpt.get("arm_gripper_idx", None)
history_len = ckpt["history_len"]

print(f"[BC-EVAL] Loaded BC History policy from {args_cli.bc_policy} (val_loss={ckpt['val_loss']:.6f}, "
      f"trained to epoch {ckpt['epoch']}, arm_only={arm_only})", flush=True)

use_hybrid = args_cli.locomotion_checkpoint is not None
if use_hybrid:
    assert arm_only, "--locomotion_checkpoint requires a BC policy trained with --arm_only"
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
    agent_cfg.policy.noise_std_type = "scalar"
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.locomotion_checkpoint)
    locomotion_policy = runner.get_inference_policy(device=device)
    print(f"[BC-EVAL] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)
    obs_dict = wrapped_env.get_observations()
else:
    obs_dict, _ = env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

def mask_arm_from_obs(obs_tensor, idx_list):
    masked = obs_tensor.clone()
    for idx in idx_list:
        masked[:, 12 + idx] = 0.0  # joint_pos_rel
        masked[:, 36 + idx] = 0.0  # joint_vel_rel
        masked[:, 60 + idx] = 0.0  # last_action
    return masked

obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
# Initialize history
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)

heights, obj_heights = [], []
print(f"[BC-EVAL] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        flat_hist = history_buffer.view(args_cli.num_envs, -1)
        if use_hybrid:
            masked_dict = obs_dict.clone() if hasattr(obs_dict, "clone") else obs_dict.copy()
            masked_dict["policy"] = mask_arm_from_obs(obs_plain, arm_gripper_idx)
            actions = locomotion_policy(masked_dict)
            actions[:, arm_gripper_idx] = policy(flat_hist)
            obs_dict, _, dones, _ = wrapped_env.step(actions)
        else:
            actions = policy(flat_hist)
            obs_dict, _, terminated, truncated, _ = env.step(actions)
            
        obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
        history_buffer = torch.cat([history_buffer[:, 1:, :], obs_plain.unsqueeze(1)], dim=1)
        
        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        obj_heights.append(obj.data.root_pos_w[:, 2].clone().cpu())
        if i % 100 == 0:
            print(f"[BC-EVAL] step {i}  mean_root_h={robot.data.root_pos_w[:, 2].mean():.4f}"
                  f"  mean_obj_h={obj.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)
obj_heights = torch.stack(obj_heights)

print("\n[BC-EVAL] === Results ===", flush=True)
print(f"Root height   -- mean: {heights.mean():.4f}", flush=True)
print(f"Object height -- mean: {obj_heights.mean():.4f}  max: {obj_heights.max():.4f}", flush=True)
lifted = (obj_heights > 0.33).any(dim=0)
print(f"Envs with object lifted >3cm at any point: {lifted.float().mean()*100:.2f}% "
      f"({int(lifted.sum())}/{args_cli.num_envs})", flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
