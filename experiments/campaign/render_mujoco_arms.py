"""Render a RolloutRecorder log (multi-env, with objects) by kinematic replay in MuJoCo -> mp4.

Picks one env (--env, or --pick best: the env whose ee_obj_dist gets smallest, preferring envs
flagged successful), draws the logged objects as boxes (static pedestal from the cfg pose, the cube
from its logged pose), and follows the robot with a 3/4 camera. Rendering is forced onto the NVIDIA
GPU via EGL (MUJOCO_GL=osmesa for CPU). Runs in the plain `venv` (MuJoCo 3.x).

Usage: venv/bin/python render_mujoco_arms.py --mjcf robot.xml --log r.npz --out r.mp4 [--pick best|worst|N]
"""
import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mjcf", required=True)
ap.add_argument("--log", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pick", default="best", help="best | median | <env index>")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--distance", type=float, default=1.0)
ap.add_argument("--azimuth", type=float, default=120.0)
ap.add_argument("--elevation", type=float, default=-12.0)
a = ap.parse_args()

d = np.load(a.log, allow_pickle=True)
N = d["root_pos"].shape[1]
dist = d["ee_obj_dist"] if "ee_obj_dist" in d.files else None
ok = d["genuine_lift"].astype(bool) if "genuine_lift" in d.files else np.ones(N, bool)
if a.pick in ("best", "median") and dist is not None:
    score = dist.min(axis=0) + np.where(ok, 0.0, 10.0)
    order = np.argsort(score)
    env = int(order[0] if a.pick == "best" else order[len(order) // 2])
else:
    env = int(a.pick) if a.pick.isdigit() else 0
print(f"[render-arms] env {env}  success_flag={bool(ok[env])}  "
      f"min ee-obj dist={dist[:, env].min():.3f} m" if dist is not None else f"[render-arms] env {env}")

boxes = json.loads(str(d["boxes_json"])) if "boxes_json" in d.files else {}
spec = mujoco.MjSpec.from_file(a.mjcf)
colors = {"object": [0.85, 0.2, 0.2, 1], "object_platform": [0.35, 0.35, 0.4, 1]}
for name, b in boxes.items():
    body = spec.worldbody.add_body(name=f"replay_{name}", mocap=True, pos=b["pos"], quat=b["rot"])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in b["size"]],
                  rgba=colors.get(name, [0.2, 0.6, 0.9, 1]), contype=0, conaffinity=0)
model = spec.compile()
model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.width)
model.vis.global_.offheight = max(model.vis.global_.offheight, a.height)
data = mujoco.MjData(model)
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
root_adr = model.jnt_qposadr[free[0]]
jadr, missing = {}, []
for k, name in enumerate(d["joint_names"]):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    if jid < 0:
        missing.append(str(name))
    else:
        jadr[k] = model.jnt_qposadr[jid]
if missing:
    print(f"[render-arms] joints not in MJCF (left at default): {missing}")
mocap = {name: model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"replay_{name}")]
         for name in boxes}


def set_pose(i, z_off=0.0):
    data.qpos[root_adr:root_adr + 3] = d["root_pos"][i, env] + np.array([0, 0, z_off])
    data.qpos[root_adr + 3:root_adr + 7] = d["root_quat_wxyz"][i, env]
    for k, adr in jadr.items():
        data.qpos[adr] = d["joint_pos"][i, env, k]
    for name, mid in mocap.items():
        if f"{name}_pos" in d.files:
            data.mocap_pos[mid] = d[f"{name}_pos"][i, env] + np.array([0, 0, z_off])
            data.mocap_quat[mid] = d[f"{name}_quat_wxyz"][i, env]
        else:
            data.mocap_pos[mid] = np.array(boxes[name]["pos"]) + np.array([0, 0, z_off])
    mujoco.mj_kinematics(model, data)


# Isaac's ground is z=0 in env-local coordinates; keep that unless the MJCF's base frame differs,
# in which case align the lowest robot geom on frame 0 to the ground.
set_pose(0)
robot_bodies = set(range(1, model.nbody)) - {model.mocap_bodyid if False else -1}
geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0
         and model.body_mocapid[model.geom_bodyid[g]] < 0]
lowest = min(data.geom_xpos[g][2] - model.geom_rbound[g] * 0.35 for g in geoms)
z_off = -lowest if abs(lowest) > 0.03 else 0.0
fps = int(round(1.0 / float(d["step_dt"])))
renderer = mujoco.Renderer(model, a.height, a.width)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
w = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=8, macro_block_size=1)
for i in range(d["root_pos"].shape[0]):
    set_pose(i, z_off)
    bz = [data.xpos[model.geom_bodyid[g]][2] for g in geoms]
    cam.lookat[:] = [data.qpos[root_adr], data.qpos[root_adr + 1], 0.5 * (min(bz) + max(bz))]
    renderer.update_scene(data, camera=cam)
    w.append_data(renderer.render())
w.close()
print(f"[render-arms] {d['root_pos'].shape[0]} frames @ {fps} fps -> {a.out}  (z_off={z_off:.3f})")
