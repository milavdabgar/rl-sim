"""Standalone diagnostic: measures the actual gripper-to-object XY distance and Z height
difference achieved by a trained PickPlace checkpoint, to calibrate a decomposed
horizontal/vertical grasp-pose gate with real numbers instead of another guess.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
agent_cfg.policy.noise_std_type = "scalar"

env = gym.make(args_cli.task, cfg=env_cfg)

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)

obj = env.unwrapped.scene["object"]
ee_frame = env.unwrapped.scene["ee_frame"]
robot = env.unwrapped.scene["robot"]
gripper_joint_ids, _ = robot.find_joints(["l_gripper"])

obs = env.get_observations()
xy_dists, z_diffs, full_dists, gripper_poses = [], [], [], []

print(f"[DIAG] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        obj_pos = obj.data.root_pos_w
        ee_pos = ee_frame.data.target_pos_w[:, 0, :]
        xy_dist = torch.norm(obj_pos[:, :2] - ee_pos[:, :2], dim=1)
        z_diff = torch.abs(obj_pos[:, 2] - ee_pos[:, 2])
        full_dist = torch.norm(obj_pos - ee_pos, dim=1)
        gpos = robot.data.joint_pos[:, gripper_joint_ids].squeeze(-1)
        xy_dists.append(xy_dist.cpu())
        z_diffs.append(z_diff.cpu())
        full_dists.append(full_dist.cpu())
        gripper_poses.append(gpos.cpu())

xy_dists = torch.stack(xy_dists)
z_diffs = torch.stack(z_diffs)
full_dists = torch.stack(full_dists)
gripper_poses = torch.stack(gripper_poses)

print("\n[DIAG] === Gripper-to-object geometry over rollout ===", flush=True)
print(f"Full 3D distance -- mean: {full_dists.mean():.4f}  p10: {full_dists.flatten().kthvalue(int(0.1*full_dists.numel())).values:.4f}  min: {full_dists.min():.4f}", flush=True)
print(f"XY distance       -- mean: {xy_dists.mean():.4f}  p10: {xy_dists.flatten().kthvalue(int(0.1*xy_dists.numel())).values:.4f}  min: {xy_dists.min():.4f}", flush=True)
print(f"Z difference      -- mean: {z_diffs.mean():.4f}  p10: {z_diffs.flatten().kthvalue(int(0.1*z_diffs.numel())).values:.4f}  min: {z_diffs.min():.4f}", flush=True)
print(f"Gripper joint pos -- mean: {gripper_poses.mean():.4f}  max(closed): {gripper_poses.max():.4f}  min(open): {gripper_poses.min():.4f}", flush=True)

# fraction of steps where XY<thresh AND Z<thresh, for a few candidate thresholds
for xy_t, z_t in [(0.08, 0.08), (0.10, 0.10), (0.12, 0.12), (0.15, 0.15)]:
    frac = ((xy_dists < xy_t) & (z_diffs < z_t)).float().mean()
    print(f"Frac steps with XY<{xy_t} AND Z<{z_t}: {frac*100:.2f}%", flush=True)

env.close()
simulation_app.close()
