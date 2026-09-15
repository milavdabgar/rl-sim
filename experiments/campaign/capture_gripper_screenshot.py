"""Renders a screenshot of the robot's gripper and the object, to visually resolve the
gripper-to-object geometric alignment question that numeric queries left ambiguous."""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--out", type=str, default="/tmp/gripper_screenshot.png")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

import torch
import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1
env = gym.make(args_cli.task, cfg=env_cfg)
env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]
ee_pos = robot.data.body_pos_w[0, robot.find_bodies(["l_gripper_link"])[0][0]].cpu().numpy()
obj_pos = obj.data.root_pos_w[0].cpu().numpy()
print(f"[SCREENSHOT] ee_pos={ee_pos}  obj_pos={obj_pos}", flush=True)

camera_cfg = CameraCfg(
    prim_path="/World/DebugCam",
    update_period=0,
    height=720,
    width=1280,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 5.0)),
)
camera = Camera(camera_cfg)
# Position camera close to the gripper/object area, looking at it from the side.
mid = (ee_pos + obj_pos) / 2.0
cam_pos = mid + torch.tensor([0.0, -0.35, 0.15]).numpy()
camera.set_world_poses_from_view(
    eyes=torch.tensor([cam_pos], dtype=torch.float32),
    targets=torch.tensor([mid], dtype=torch.float32),
)

for _ in range(5):
    env.unwrapped.sim.render()
camera.update(dt=0.0)

import imageio
rgb = camera.data.output["rgb"][0].cpu().numpy()
imageio.imwrite(args_cli.out, rgb)
print(f"[SCREENSHOT] saved to {args_cli.out}", flush=True)

env.close()
simulation_app.close()
