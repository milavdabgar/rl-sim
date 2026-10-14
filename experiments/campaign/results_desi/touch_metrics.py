#!/usr/bin/env python3
"""Touch-task metrics from a logged rollout (rollout_log.py with the box/table logged).
contact_frac: share of steps with real hand-box contact (> 0.5 N, Isaac contact sensor on the box);
targets_touched: share of box placements touched at least once; box_moved: share of placements where the box
ended > 5 cm from where it was placed (pushed/knocked off); tip_dist_cm: median finger-tip-to-box distance.
Usage: touch_metrics.py rollout.npz -> one line of metrics"""
import sys

import numpy as np

d = np.load(sys.argv[1])
b, f, tip = d["box_pos"], d["box_hand_force"], d["hand_tip"]
jump = np.where(np.linalg.norm(np.diff(b, axis=0), axis=1) > 0.08)[0] + 1   # re-placements (teleports)
segs = np.split(np.arange(len(b)), jump)
touched = [bool((f[s] > 0.5).any()) for s in segs if len(s) > 5]
moved = [bool(np.linalg.norm(b[s[-1]] - b[s[0]]) > 0.05) for s in segs if len(s) > 5]
dist = np.linalg.norm(tip - b, axis=1)
print(f"contact_frac={(f > 0.5).mean():.3f} targets_touched={np.mean(touched):.2f} ({sum(touched)}/{len(touched)}) "
      f"box_moved={np.mean(moved):.2f} tip_dist_cm={np.median(dist) * 100:.1f} max_force_N={f.max():.1f}")
