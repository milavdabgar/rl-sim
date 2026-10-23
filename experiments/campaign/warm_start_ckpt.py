#!/usr/bin/env python3
"""Warm-start a curriculum run from a trained policy whose observation vector is a PREFIX of the new task's.

Pads the first actor/critic layers (and their Adam moments) with zero input columns for the extra observations,
resets the iteration counter, and writes logs/rsl_rl/<exp>/<timestamp>_<NEW_ID>/model_0.pt. curriculum_run_one.sh
then "resumes" from it (newest checkpoint for that ID) and trains the full budget. Zero columns mean the new run
starts as exactly the old policy, ignoring the new inputs until training gives them weight.
Usage: warm_start_ckpt.py SRC_ID NEW_ID EXTRA_ACTOR_OBS EXTRA_CRITIC_OBS [experiment=humanoid]
"""
import glob
import os
import sys
import time

import torch

src, new, xa, xc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
exp = sys.argv[5] if len(sys.argv) > 5 else "humanoid"
d = sorted(glob.glob(f"logs/rsl_rl/{exp}/*_{src}"))[-1]
f = max(glob.glob(d + "/model_*.pt"), key=lambda x: int(x.rsplit("_", 1)[1][:-3]))
ck = torch.load(f, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
names = list(sd.keys())                      # same order as model.parameters() (no buffers in this model)
opt = ck.get("optimizer_state_dict")
for layer, extra in (("actor.0.weight", xa), ("critic.0.weight", xc)):
    if not extra:
        continue
    w = sd[layer]
    sd[layer] = torch.cat([w, torch.zeros(w.shape[0], extra)], dim=1)
    if opt is not None:
        st = opt["state"].get(names.index(layer))
        for k in ("exp_avg", "exp_avg_sq"):
            if st is not None and k in st:
                st[k] = torch.cat([st[k], torch.zeros(st[k].shape[0], extra)], dim=1)
# 2026-10-23: the TouchWalk chain's action std crept up run after run (C338: 5-10 on most joints, vs 1-2 for the push
# walkers); C343/C346 warm-started at that noise, almost never touched under it, and dropped touching. WARM_MAX_STD
# caps the inherited std (and clears its Adam moments) so the new run explores near its parent's mean policy.
max_std = float(os.environ.get("WARM_MAX_STD", "0") or 0)
if max_std > 0 and "std" in sd:
    before = sd["std"].mean().item()
    sd["std"] = sd["std"].clamp(max=max_std)
    if opt is not None and names.index("std") in opt["state"]:
        st = opt["state"][names.index("std")]
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                st[k].zero_()
    print(f"std capped at {max_std}: mean {before:.2f} -> {sd['std'].mean().item():.2f}")
ck["iter"] = 0
ck["infos"] = {"warm_start_from": f}
out = f"logs/rsl_rl/{exp}/{time.strftime('%Y-%m-%d_%H-%M-%S')}_{new}"
os.makedirs(out, exist_ok=True)
torch.save(ck, out + "/model_0.pt")
print(f"{f} -> {out}/model_0.pt (actor in {sd['actor.0.weight'].shape[1]}, critic in {sd['critic.0.weight'].shape[1]})")
