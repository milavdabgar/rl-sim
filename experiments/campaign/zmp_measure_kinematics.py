import argparse
from isaaclab.app import AppLauncher
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()
robot = env.unwrapped.scene["robot"]

hip_ids, _ = robot.find_bodies(["l_hip_pitch_link"])
knee_ids, _ = robot.find_bodies(["l_knee_link"])
ank_ids, _ = robot.find_bodies(["l_ank_pitch_link"])

pos_hip = robot.data.body_pos_w[0, hip_ids[0]]
pos_knee = robot.data.body_pos_w[0, knee_ids[0]]
pos_ank = robot.data.body_pos_w[0, ank_ids[0]]

print(f"Hip pos: {pos_hip}")
print(f"Knee pos: {pos_knee}")
print(f"Ank pos: {pos_ank}")

thigh_vec = pos_knee - pos_hip
calf_vec = pos_ank - pos_knee

print(f"Thigh vector: {thigh_vec} (Length: {torch.norm(thigh_vec):.4f})")
print(f"Calf vector: {calf_vec} (Length: {torch.norm(calf_vec):.4f})")

env.close()
simulation_app.close()
