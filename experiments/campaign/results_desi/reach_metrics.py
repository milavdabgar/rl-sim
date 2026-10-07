#!/usr/bin/env python3
"""Hand position vs the reach target box, from a logged rollout (MuJoCo FK). Contact sheets can mislead for arm
tasks (a forward reach toward the camera looks like 'arm up'), so reach runs are judged on these numbers.
Usage (from results_desi/mjcf): reach_metrics.py bhl_scene.xml rollout.npz -> one line of metrics"""
import sys

import mujoco
import numpy as np

LO, HI = np.array([0.08, -0.22, -0.30]), np.array([0.30, -0.02, 0.05])   # = bhl_register.R_LO / R_HI
m = mujoco.MjModel.from_xml_path(sys.argv[1]); x = mujoco.MjData(m); d = np.load(sys.argv[2], allow_pickle=True)
qadr = {m.joint(i).name: m.jnt_qposadr[i] for i in range(m.njnt)}
sh, h, base = m.body("arm_right_shoulder_pitch").id, m.body("arm_right_hand_link").id, m.body("base").id
rel = []
for t in range(len(d["root_pos"])):
    x.qpos[:3], x.qpos[3:7] = d["root_pos"][t], d["root_quat_wxyz"][t]
    for j, n in enumerate(d["joint_names"]):
        if n in qadr:
            x.qpos[qadr[n]] = d["joint_pos"][t, j]
    mujoco.mj_kinematics(m, x)
    rel.append(x.xmat[base].reshape(3, 3).T @ (x.xpos[h] - x.xpos[sh]))
rel = np.array(rel)
inside = float(np.all((rel > LO) & (rel < HI), axis=1).mean())
span = np.percentile(rel, 95, axis=0) - np.percentile(rel, 5, axis=0)
print(f"hand_in_box={inside:.3f} hand_span_cm={np.round(span * 100, 1).tolist()} hand_z_p5_p95_cm=[{np.percentile(rel[:, 2], 5) * 100:.1f}, {np.percentile(rel[:, 2], 95) * 100:.1f}]")
