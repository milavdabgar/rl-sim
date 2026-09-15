"""Queries the l_gripper_link prim's actual collision geometry bounding box, in the link's
own local frame, directly from the USD stage -- a precise, simulation-noise-free way to find
where the gripper's physical extent actually is relative to the frame IK/rewards target.
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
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
from pxr import UsdGeom, Usd
import omni.usd

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = 1
env = gym.make(args_cli.task, cfg=env_cfg)

robot = env.unwrapped.scene["robot"]
ee_body_ids, ee_body_names = robot.find_bodies(["l_gripper_link"])
link_world_pos = robot.data.body_pos_w[0, ee_body_ids[0]].cpu().numpy()
print(f"[GEOM] l_gripper_link world position (physx, from robot.data.body_pos_w): {link_world_pos}", flush=True)

stage = omni.usd.get_context().get_stage()
gripper_prim_path = "/World/envs/env_0/Robot/l_gripper_link"
gripper_prim = stage.GetPrimAtPath(gripper_prim_path)
print(f"[GEOM] gripper prim valid: {gripper_prim.IsValid()}", flush=True)

print("[GEOM] children of l_gripper_link:", flush=True)
for child in gripper_prim.GetChildren():
    print(f"  {child.GetPath()} ({child.GetTypeName()})", flush=True)

# WORLD-frame bounding box -- unambiguous, since we compare directly against the
# independently-measured world position of the link's own physx origin above (avoids any
# confusion about what "local" means for a USD prim with its own non-identity xformOps).
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
world_bbox = cache.ComputeWorldBound(gripper_prim)
wrange = world_bbox.GetRange()
wcenter = wrange.GetMidpoint()
print(f"[GEOM] l_gripper_link WORLD bounding box: min={wrange.GetMin()} max={wrange.GetMax()}", flush=True)
print(f"[GEOM] WORLD bbox center: {wcenter}", flush=True)
offset = [wcenter[i] - link_world_pos[i] for i in range(3)]
print(f"[GEOM] Offset (mesh center - physx link origin), WORLD frame: {offset}", flush=True)

import torch
import isaaclab.utils.math as math_utils
link_quat = robot.data.body_quat_w[0, ee_body_ids[0]].unsqueeze(0)
offset_world_t = torch.tensor([offset], dtype=torch.float32, device=link_quat.device)
offset_local = math_utils.quat_apply_inverse(link_quat, offset_world_t)
print(f"[GEOM] Offset converted to l_gripper_link's LOCAL frame (stable across arm poses): "
      f"{offset_local[0].cpu().numpy()}", flush=True)

env.close()
simulation_app.close()
