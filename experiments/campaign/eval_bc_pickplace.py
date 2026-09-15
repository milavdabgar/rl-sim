"""Evaluates the behavior-cloned pick-and-place policy (train_bc_pickplace.py) by rolling
it out directly in the simulator -- pure policy(obs) -> action, no IK, no scripted attach,
no frozen locomotion policy for legs. A single unified network for everything. Measures
success rate the same way as pickplace_decoupled_rollout.py for direct comparison against
the ~38-40% hybrid-architecture baseline it was trained to imitate.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--bc_policy", type=str, default="demos/pickplace_bc_policy.pt")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=800)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import torch.nn as nn
import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


class BCPolicy(nn.Module):
    def __init__(self, obs_dim=84, action_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.bc_policy, weights_only=False)
policy = BCPolicy(ckpt["obs_dim"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
print(f"[BC-EVAL] Loaded BC policy from {args_cli.bc_policy} (val_loss={ckpt['val_loss']:.6f}, "
      f"trained to epoch {ckpt['epoch']})", flush=True)

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)
obs_dict, _ = env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

heights, obj_heights = [], []
print(f"[BC-EVAL] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        obs = obs_dict["policy"]
        actions = policy(obs)
        obs_dict, _, terminated, truncated, _ = env.step(actions)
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
