"""Gait-quality metrics from a rollout_log.py .npz, computed by kinematic replay in MuJoCo.

Reported (all from the logged poses, so they describe what the video shows):
  speed        achieved forward speed (m/s, displacement / time, last 10 s)
  tilt_rms     torso tilt from vertical, RMS (deg)
  hip_h        mean hip height and its min..max range (m) -- bend-down should show a large range
  clearance    median per-step peak foot height above its stance height (cm)
  single_sup   fraction of time exactly one foot is on the ground (walking: high)
  double_sup   fraction with both feet down;  flight: fraction with neither (running needs > 0)
  step_hz      foot touchdowns per second (both feet)
  stance_w     mean lateral distance between the feet (m)
Usage: venv/bin/python gait_metrics.py --mjcf scene.xml --foot-regex 'ankle_roll' --hip-regex 'hip_roll' r1.npz [r2.npz ...]
"""
import argparse
import json
import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mjcf", required=True)
ap.add_argument("--foot-regex", default="ankle_roll")
ap.add_argument("--hip-regex", default="hip_roll")
ap.add_argument("--contact-height", type=float, default=0.02, help="foot counts as down below min+this (m)")
ap.add_argument("rollouts", nargs="+")
a = ap.parse_args()

model = mujoco.MjModel.from_xml_path(a.mjcf)
data = mujoco.MjData(model)
free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
radr = model.jnt_qposadr[free]
bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(model.nbody)]
feet = [i for i, n in enumerate(bodies) if n and re.search(a.foot_regex, n)]
hips = [i for i, n in enumerate(bodies) if n and re.search(a.hip_regex, n)]
assert len(feet) == 2, f"expected 2 feet, got {[bodies[i] for i in feet]}"

rows = {}
for path in a.rollouts:
    d = np.load(path, allow_pickle=True)
    jadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(n))] for n in d["joint_names"]]
    T = len(d["t"])
    foot = np.zeros((T, 2, 3))
    hip = np.zeros(T)
    tilt = np.zeros(T)
    for i in range(T):
        data.qpos[radr:radr + 3] = d["root_pos"][i]
        data.qpos[radr + 3:radr + 7] = d["root_quat_wxyz"][i]
        data.qpos[jadr] = d["joint_pos"][i]
        mujoco.mj_kinematics(model, data)
        foot[i] = data.xpos[feet]
        hip[i] = data.xpos[hips, 2].mean()
        R = data.xmat[model.jnt_bodyid[free]].reshape(3, 3)
        tilt[i] = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    dt = float(d["step_dt"])
    s = int(2.0 / dt)  # skip the first 2 s (settling)
    fz = foot[s:, :, 2]
    ground = fz.min()
    down = fz < ground + a.contact_height
    single = (down.sum(1) == 1).mean()
    double = (down.sum(1) == 2).mean()
    flight = (down.sum(1) == 0).mean()
    touch = ((~down[:-1]) & down[1:]).sum()
    # clearance: peak height of each swing (between touchdowns) above the foot's stance height
    peaks = []
    for k in range(2):
        z, dn = fz[:, k], down[:, k]
        cur = None
        for zz, dd in zip(z, dn):
            if not dd:
                cur = max(cur or 0, zz - ground)
            elif cur is not None:
                peaks.append(cur)
                cur = None
    disp = d["root_pos"][-1, :2] - d["root_pos"][s, :2]
    lat = foot[s:, 0, :2] - foot[s:, 1, :2]
    if np.linalg.norm(disp) > 0.3:   # walking: sideways w.r.t. the travel direction
        heading = disp / np.linalg.norm(disp)
        stance_w = np.abs(lat @ np.array([-heading[1], heading[0]])).mean()
    else:   # standing (fix 2026-10-16): drift direction is random -> use the robot's own lateral axis (yaw)
        q = d["root_quat_wxyz"][s:]
        yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        stance_w = np.abs(lat[:, 0] * -np.sin(yaw) + lat[:, 1] * np.cos(yaw)).mean()
    rows[os.path.basename(path)] = {
        "speed": round(float(np.linalg.norm(disp) / ((T - s) * dt)), 3),
        "tilt_rms": round(float(np.sqrt((tilt[s:] ** 2).mean())), 1),
        "hip_h": round(float(hip[s:].mean()), 3),
        "hip_range": [round(float(hip[s:].min()), 3), round(float(hip[s:].max()), 3)],
        "clearance_cm": round(100 * float(np.median(peaks)) if peaks else 0.0, 1),
        "single_sup": round(float(single), 2), "double_sup": round(float(double), 2),
        "flight": round(float(flight), 3),
        "step_hz": round(float(touch / ((T - s) * dt)), 2),
        "stance_w": round(float(stance_w), 3),
    }
print(json.dumps(rows, indent=1))
