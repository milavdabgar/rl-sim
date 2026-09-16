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
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
default_pos = robot.data.default_joint_pos.clone()
foot_ids, _ = contact_sensor.find_bodies(".*ank_roll_link")

def get_ik(hip_pitch):
    L1 = 0.0969
    L2 = 0.0891
    val = - (L1/L2) * math.sin(hip_pitch)
    if val > 1.0 or val < -1.0:
        return None, None
    hip_knee = math.asin(val)
    knee = hip_knee - hip_pitch
    ank_pitch = -hip_knee
    return knee, ank_pitch

def dynamic_jump(crouch_depth, crouch_steps, explode_steps, label):
    crouch_hip = crouch_depth
    crouch_knee, crouch_ank = get_ik(crouch_hip)
    if crouch_knee is None:
        return
        
    target = default_pos.clone()
    heights = []
    
    # Overwrite efforts and stiffness
    stiffness = torch.ones_like(robot.data.default_joint_pos) * 100.0
    damping = torch.ones_like(robot.data.default_joint_pos) * 0.1
    effort = torch.ones_like(robot.data.default_joint_pos) * 100.0 # 100 Nm max
    
    robot.write_joint_stiffness_to_sim(stiffness)
    robot.write_joint_damping_to_sim(damping)
    robot.write_joint_effort_limit_to_sim(effort)
    
    # Phase 1: Crouch gradually
    for i in range(crouch_steps):
        alpha = (i+1) / crouch_steps
        hip = alpha * crouch_hip
        knee, ank = get_ik(hip)
        
        for jn, val in zip(["l_hip_pitch", "r_hip_pitch"], [hip, hip]):
            target[:, robot.find_joints([jn])[0][0]] = val
        for jn, val in zip(["l_knee", "r_knee"], [knee, knee]):
            target[:, robot.find_joints([jn])[0][0]] = val
        for jn, val in zip(["l_ank_pitch", "r_ank_pitch"], [ank, ank]):
            target[:, robot.find_joints([jn])[0][0]] = val

        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(dt=env.unwrapped.sim.get_physics_dt())
        heights.append(robot.data.root_pos_w[:, 2].clone())
        
    crouch_h = heights[-1].mean().item()
        
    # Phase 2: Explode
    target = default_pos.clone()
    for jn, val in zip(["l_hip_pitch", "r_hip_pitch"], [0.5, 0.5]): # push hip forward
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_knee", "r_knee"], [-0.5, -0.5]): # extend knee
        target[:, robot.find_joints([jn])[0][0]] = val
    for jn, val in zip(["l_ank_pitch", "r_ank_pitch"], [0.3, 0.3]): # push toes down
        target[:, robot.find_joints([jn])[0][0]] = val
        
    for i in range(explode_steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(dt=env.unwrapped.sim.get_physics_dt())
        heights.append(robot.data.root_pos_w[:, 2].clone())
        
    # Phase 3: Fly / Land (relax back to default)
    target = default_pos.clone()
    for i in range(100):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(dt=env.unwrapped.sim.get_physics_dt())
        heights.append(robot.data.root_pos_w[:, 2].clone())

    h = torch.stack(heights)
    max_h = h.max(dim=0)[0].mean().item()
    
    print(f"[JUMP] {label}: crouch_h={crouch_h:.4f} max_h={max_h:.4f} (delta={max_h - 0.2800:.4f})", flush=True)

print("[JUMP] === Testing God-Mode Jump (100Nm) ===", flush=True)
for crouch in [-0.5, -0.7]:
    for steps in [15, 30]:
        env.reset()
        dynamic_jump(crouch, steps, 10, f"crouch={crouch} t_crouch={steps}")

env.close()
simulation_app.close()
