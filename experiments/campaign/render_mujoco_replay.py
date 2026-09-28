"""Render a logged Isaac rollout (rollout_log.py .npz) by kinematic replay in MuJoCo -> mp4.

Runs in the plain `venv` (MuJoCo 3.x). Rendering is forced onto the NVIDIA GPU through EGL
(the AMD R9700 is reserved for other work); set MUJOCO_GL=osmesa to use CPU software rendering.
The model's feet are aligned to the ground on the first frame (Isaac and MuJoCo exports can differ
in the base-frame height), and the camera tracks the robot from a 3/4 front-side view.

Usage: venv/bin/python render_mujoco_replay.py --mjcf scene.xml --rollout r.npz --out r.mp4 [--side]
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mjcf", required=True)
ap.add_argument("--rollout", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--distance", type=float, default=1.3)
ap.add_argument("--azimuth", type=float, default=135.0, help="deg; 90 = side view")
ap.add_argument("--elevation", type=float, default=-8.0)
ap.add_argument("--title", default="")
a = ap.parse_args()

d = np.load(a.rollout, allow_pickle=True)
model = mujoco.MjModel.from_xml_path(a.mjcf)
model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.width)
model.vis.global_.offheight = max(model.vis.global_.offheight, a.height)
data = mujoco.MjData(model)
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
assert free, "model has no free joint"
root_adr = model.jnt_qposadr[free[0]]
jadr = {}
for name in d["joint_names"]:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
    assert jid >= 0, f"joint {name} not in MJCF"
    jadr[str(name)] = model.jnt_qposadr[jid]


def set_pose(i, z_off=0.0):
    data.qpos[root_adr:root_adr + 3] = d["root_pos"][i] + np.array([0, 0, z_off])
    data.qpos[root_adr + 3:root_adr + 7] = d["root_quat_wxyz"][i]
    for k, name in enumerate(d["joint_names"]):
        data.qpos[jadr[str(name)]] = d["joint_pos"][i, k]
    mujoco.mj_kinematics(model, data)


# ground alignment: lowest geom point of the robot on frame 0 -> z = 0 (ignores the floor plane)
set_pose(0)
robot_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0]
lowest = min(data.geom_xpos[g][2] - model.geom_rbound[g] * 0.35 for g in robot_geoms)
z_off = -lowest
fps = int(round(1.0 / float(d["step_dt"])))
renderer = mujoco.Renderer(model, a.height, a.width)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
w = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=8, macro_block_size=1)
for i in range(len(d["t"])):
    set_pose(i, z_off)
    body_z = data.xpos[1:, 2]  # all robot bodies (body 0 is the world)
    cam.lookat[:] = [data.qpos[root_adr], data.qpos[root_adr + 1], 0.5 * (body_z.min() + body_z.max())]
    renderer.update_scene(data, camera=cam)
    w.append_data(renderer.render())
w.close()
print(f"[render] {len(d['t'])} frames @ {fps} fps -> {a.out}")
