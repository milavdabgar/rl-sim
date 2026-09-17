import argparse
from isaaclab.app import AppLauncher
import sys
import os
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--act_policy", type=str, default="/home/milav/code/rl-sim/experiments/campaign/demos/jump_act_policy.pt")
parser.add_argument("--steps", type=int, default=200)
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
from train_act_jump import ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.act_policy, weights_only=False)
policy = ACTPolicy(ckpt["obs_dim"], ckpt["history_len"], ckpt["chunk_size"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
history_len = ckpt["history_len"]
chunk_size = ckpt["chunk_size"]

print(f"[ACT-EVAL] Loaded ACT jump policy from {args_cli.act_policy} (val_loss={ckpt['val_loss']:.6f})", flush=True)

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)

obs_dict, _ = env.reset()
robot = env.unwrapped.scene["robot"]

# Overwrite efforts and stiffness
stiffness = torch.ones_like(robot.data.default_joint_pos) * 100.0
damping = torch.ones_like(robot.data.default_joint_pos) * 0.1
effort = torch.ones_like(robot.data.default_joint_pos) * 100.0
robot.write_joint_stiffness_to_sim(stiffness)
robot.write_joint_damping_to_sim(damping)
robot.write_joint_effort_limit_to_sim(effort)

obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)

ensemble_buffer = torch.zeros(args_cli.num_envs, chunk_size, ckpt["action_dim"], device=device)
ensemble_counts = torch.zeros(args_cli.num_envs, chunk_size, 1, device=device)

heights = []
print(f"[ACT-EVAL] Rolling out {args_cli.steps} steps...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        flat_hist = history_buffer.view(args_cli.num_envs, -1)
        pred_chunk = policy(flat_hist)
        
        if getattr(args_cli, "no_ensemble", False):
            curr_action = pred_chunk[:, 0, :]
        else:
            ensemble_buffer += pred_chunk
            ensemble_counts += 1.0
            curr_action = ensemble_buffer[:, 0, :] / ensemble_counts[:, 0, :]
            
            ensemble_buffer = torch.roll(ensemble_buffer, shifts=-1, dims=1)
            ensemble_counts = torch.roll(ensemble_counts, shifts=-1, dims=1)
            ensemble_buffer[:, -1, :] = 0.0
            ensemble_counts[:, -1, :] = 0.0

        obs_dict, _, terminated, truncated, _ = env.step(curr_action)
        dones = terminated | truncated
        
        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            ensemble_buffer[done_ids] = 0.0
            ensemble_counts[done_ids] = 0.0
            
        obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
        history_buffer = torch.cat([history_buffer[:, 1:, :], obs_plain.unsqueeze(1)], dim=1)
        
        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        
        if i % 50 == 0:
            print(f"[ACT-EVAL] step {i}  mean_height={robot.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)

print("\n[ACT-EVAL] === Results ===", flush=True)
max_h = heights.max(dim=0)[0]
jumped = max_h > 0.285
print(f"Envs that lifted off (>28.5cm): {jumped.float().mean()*100:.2f}% "
      f"({int(jumped.sum())}/{args_cli.num_envs})", flush=True)
print(f"Mean max height across all envs: {max_h.mean().item():.4f}m", flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
