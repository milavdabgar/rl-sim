"""Filter every stored rollout by the gate (planning/GPU_PLAN_2026-11.md): heading drift scaled to 15 s, forward speed, falls.
Most runs predate the logged yaw metric; this recomputes it from the rollouts. The survivors' sheets/<ID>_vx*.jpg still
need looking at before any verdict.

  ../../../venv/bin/python heading_filter.py
"""
import glob
import os
import re

import numpy as np

ev = {}
for line in open("auto_eval.tsv"):
    r = line.rstrip("\n").split("\t")
    if len(r) >= 3:
        ev[r[0]] = line
res = []
for f in sorted(glob.glob("rollouts/C*_vx*.npz") + glob.glob("rollouts/C*_walk0.4.npz")):
    n = os.path.basename(f)[:-4]
    c, clip = n.split("_", 1)
    try:
        d = np.load(f)
        Q, t, p = d[[k for k in d.files if "quat" in k][0]], d["t"], d["root_pos"]
    except Exception:
        continue
    if Q.ndim > 2:
        Q, p = Q[:, 0], p[:, 0] if p.ndim > 2 else p
    w, x, y, z = Q.T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    i = np.searchsorted(t, 1.0)
    dur = t[-1] - t[i]
    fw = np.array([np.cos(yaw[i]), np.sin(yaw[i])])
    m = re.findall(r"det_fall_rate=([0-9.]+)", ev.get(c, ""))
    task = ev[c].split("\t")[1].replace("Velocity-DesiLite-", "").replace("-v0", "") if c in ev else ""
    res.append((c, clip, task, round(float(np.degrees(yaw[-1] - yaw[i]) * 15 / dur)),
                round(float((p[-1, :2] - p[i, :2]) @ fw / dur), 2), float(m[-1]) if m else None))
print("clips", len(res))
print("walk: |drift| < 20 deg/15 s, forward > 0.3 m/s, falls <= 3%")
for r in res:
    if r[1] != "vx0.0" and abs(r[3]) < 20 and r[4] > 0.3 and r[5] is not None and r[5] <= 0.03:
        print(" ", r)
print("stand: |drift| < 20 deg/15 s, falls <= 3%")
for r in res:
    if r[1] == "vx0.0" and abs(r[3]) < 20 and r[5] is not None and r[5] <= 0.03:
        print(" ", r)
