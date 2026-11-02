"""Heading checks for a rollout .npz (rollout_log.py), added 2026-11-02 after the videos showed every candidate turning
while told to stand and C368 walking in circles, which speed/fall metrics never saw.
  yaw_drift_deg  total heading change, start to end (the command is yaw rate 0)
  walk_fwd       speed along the starting heading, m/s (a circle scores ~0; walk_speed is the net distance and does not)
"""
import sys

import numpy as np

d = np.load(sys.argv[1])
w, x, y, z = d["root_quat_wxyz"].T
yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
t, p, i0 = d["t"], d["root_pos"][:, :2], min(50, len(d["t"]) // 4)
fwd = np.array([np.cos(yaw[i0]), np.sin(yaw[i0])])
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
print(f"{prefix}yaw_drift_deg={np.degrees(yaw[-1] - yaw[i0]):.0f} {prefix}fwd={float((p[-1] - p[i0]) @ fwd / (t[-1] - t[i0])):.2f}")
