#!/usr/bin/env python3
"""Final reward / fall rate / action rate for a curriculum run, read from its TensorBoard event files.

Used by curriculum_run_one.sh (2026-10-05): after a power-cut resume the console log can miss the resumed
segment, so scraping it recorded 0% falls (C256, C269, C280). TensorBoard events are written by the trainer
itself into each "{timestamp}_{ID}" folder; this takes the scalars at the highest step across all of them.
Prints: reward fall_rate action_rate_l2 last_step   (or nothing if no events are found)
"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_id = sys.argv[1]
best = {}  # tag -> (step, value)
for d in glob.glob(f"logs/rsl_rl/*/*_{run_id}"):
    ea = EventAccumulator(d, size_guidance={"scalars": 0})
    ea.Reload()
    for tag in ea.Tags().get("scalars", []):
        ev = ea.Scalars(tag)
        if ev and (tag not in best or ev[-1].step >= best[tag][0]):
            best[tag] = (ev[-1].step, ev[-1].value)
if "Train/mean_reward" in best:
    step = best["Train/mean_reward"][0]
    falls = sum(v for t, (s, v) in best.items()
                if t.startswith("Episode_Termination/") and not t.endswith("/time_out") and s == step)
    ar = best.get("Episode_Reward/action_rate_l2", (0, float("nan")))[1]
    print(f"{best['Train/mean_reward'][1]:.2f} {falls:.4f} {ar:.4f} {step}")
