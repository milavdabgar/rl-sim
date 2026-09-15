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

stage = omni.usd.get_context().get_stage()
gripper_prim_path = "/World/envs/env_0/Robot/l_gripper_link"
gripper_prim = stage.GetPrimAtPath(gripper_prim_path)
print(f"[GEOM] gripper prim valid: {gripper_prim.IsValid()}", flush=True)

print("[GEOM] children of l_gripper_link:", flush=True)
for child in gripper_prim.GetChildren():
    print(f"  {child.GetPath()} ({child.GetTypeName()})", flush=True)

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
bbox = cache.ComputeLocalBound(gripper_prim)
range_ = bbox.GetRange()
print(f"[GEOM] l_gripper_link LOCAL bounding box: min={range_.GetMin()} max={range_.GetMax()}", flush=True)
print(f"[GEOM] local bbox center: {range_.GetMidpoint()}", flush=True)

# also check any mesh children directly for their own local extents
for child in gripper_prim.GetChildren():
    if child.IsA(UsdGeom.Mesh) or child.IsA(UsdGeom.Xformable):
        child_bbox = cache.ComputeLocalBound(child)
        r = child_bbox.GetRange()
        if not r.IsEmpty():
            print(f"[GEOM] child {child.GetPath()} local bbox: min={r.GetMin()} max={r.GetMax()}"
                  f" center={r.GetMidpoint()}", flush=True)

env.close()
simulation_app.close()
