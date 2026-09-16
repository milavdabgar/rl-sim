import argparse
from isaaclab.app import AppLauncher
import torch
import math

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
parser.add_argument("--num_envs", type=int, default=16)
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
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()

robot = env.unwrapped.scene["robot"]
default_pos = robot.data.default_joint_pos.clone()

def test_ik_crouch(hip_pitch, steps, label):
    L1 = 0.0969
    L2 = 0.0891
    
    val = - (L1/L2) * math.sin(hip_pitch)
    if val > 1.0 or val < -1.0:
        print(f"Invalid hip pitch {hip_pitch}")
        return
        
    hip_knee = math.asin(val)
    knee = hip_knee - hip_pitch
    ank_pitch = -hip_knee
    
    target = default_pos.clone()
    for jn, val in zip(["l_hip_pitch", "r_hip_pitch"], [hip_pitch, hip_pitch]):
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_knee", "r_knee"], [knee, knee]):
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_ank_pitch", "r_ank_pitch"], [ank_pitch, ank_pitch]):
        target[:, robot.find_joints([jn])[0][0]] = val

    heights = []
    for i in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(dt=env.unwrapped.sim.get_physics_dt())
        heights.append(robot.data.root_pos_w[:, 2].clone())

    h = torch.stack(heights)
    print(f"[ZMP-IK] {label}: hip={hip_pitch:.3f} knee={knee:.3f} ank={ank_pitch:.3f} "
          f"-> final root H={h[-1].mean():.4f} (std={h[-1].std():.4f}, min={h.min():.4f})", flush=True)

print("[ZMP] === Sweeping CoM IK crouch ===", flush=True)
for hip in [-0.1, -0.3, -0.5, -0.7]:
    env.reset()
    test_ik_crouch(hip, 150, f"hip={hip:.2f}")

env.close()
simulation_app.close()
