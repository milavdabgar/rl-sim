"""Render a logged Isaac rollout (rollout_log.py .npz) by kinematic replay in MuJoCo -> mp4.

Runs in the plain `venv` (MuJoCo 3.x). Rendering is forced onto the NVIDIA GPU through EGL
(the AMD R9700 is reserved for other work); set MUJOCO_GL=osmesa to use CPU software rendering.
The model's feet are aligned to the ground on the first frame (Isaac and MuJoCo exports can differ
in the base-frame height), and the camera tracks the robot from a 3/4 front-side view.

Usage: venv/bin/python render_mujoco_replay.py --mjcf scene.xml --rollout r.npz --out r.mp4 [--side]
"""
import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
if "box_pos" in d.files:   # touch task: draw the table top and the box as mocap bodies (visual only)
    import bhl_register as _br
    spec = mujoco.MjSpec.from_file(a.mjcf)
    for name, half, rgba in (("table", [s_ / 2 for s_ in _br.TABLE_SIZE], [0.55, 0.38, 0.2, 1]),
                             ("box", [_br.BOX_HALF] * 3, [0.9, 0.15, 0.1, 1])):
        b = spec.worldbody.add_body(name=f"obj_{name}", mocap=True)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, rgba=rgba, contype=0, conaffinity=0)
    model = spec.compile()
else:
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
    if "box_pos" in d.files:
        for k, name in enumerate(("table", "box")):
            data.mocap_pos[k] = d[f"{name}_pos"][i] + np.array([0, 0, z_off])
            data.mocap_quat[k] = d[f"{name}_quat_wxyz"][i]
    mujoco.mj_kinematics(model, data)


# ground alignment: lowest geom point of the robot on frame 0 -> z = 0 (ignores the floor plane)
set_pose(0)
robot_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0 and not model.body(model.geom_bodyid[g]).name.startswith("obj_")]
lowest = min(data.geom_xpos[g][2] - model.geom_rbound[g] * 0.35 for g in robot_geoms)
z_off = -lowest
fps = int(round(1.0 / float(d["step_dt"])))
renderer = mujoco.Renderer(model, a.height, a.width)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
if "box_pos" in d.files and a.azimuth == 135.0:   # touch task: keep the front-right view relative to the robot's yaw
    w0, x0, y0, z0 = d["root_quat_wxyz"][0]
    cam.azimuth = 135.0 + np.degrees(np.arctan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0)))
w = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=8, macro_block_size=1)
for i in range(len(d["t"])):
    set_pose(i, z_off)
    body_z = data.xpos[1:model.nbody - model.nmocap, 2]  # all robot bodies (body 0 is the world; mocap objects last)
    cam.lookat[:] = [data.qpos[root_adr], data.qpos[root_adr + 1], 0.5 * (body_z.min() + body_z.max())]
    renderer.update_scene(data, camera=cam)
    w.append_data(renderer.render())
w.close()
print(f"[render] {len(d['t'])} frames @ {fps} fps -> {a.out}")
