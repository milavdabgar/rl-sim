import torch
import torch.nn as nn

# AiNex leg lengths (approximate from typical humanoid proportions, we can learn them or just optimize)
# Actually we can just do a kinematic chain simulation in PyTorch!
# Even better, since we have the Isaac Sim environment, we can do an optimization over a few steps in Isaac Sim,
# or extract the exact link lengths.

import argparse
from isaaclab.app import AppLauncher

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

# Get default pose lengths
hip_idx = robot.find_joints(["l_hip_pitch"])[0][0]
knee_idx = robot.find_joints(["l_knee"])[0][0]
ank_idx = robot.find_joints(["l_ank_pitch"])[0][0]

hip_link, _ = robot.find_bodies(["l_hip_pitch_link"]) # or similar
knee_link, _ = robot.find_bodies(["l_knee_link"])
ank_link, _ = robot.find_bodies(["l_ank_pitch_link"])
foot_link, _ = robot.find_bodies(["l_ank_roll_link"])

print(f"hip_link={hip_link}, knee={knee_link}, ank={ank_link}, foot={foot_link}")

env.close()
simulation_app.close()
