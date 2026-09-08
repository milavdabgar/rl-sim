#!/usr/bin/env python3
"""Generate the experiment queue.

Three blocks, all on BUILT-IN Isaac Lab tasks. That constraint is deliberate:
authoring the rotary-pendulum / SO-101 / quadcopter environments is real work
with correctness risk, and an unattended multi-day run is the worst place to
discover an environment is subtly wrong. Everything here uses tasks NVIDIA
ships and validates.

  A  camera VRAM         the Phase 0 gate. Every throughput number measured so
                         far is bare locomotion; two SSIP projects put a depth
                         camera in the loop and nobody has measured what that
                         costs. Cheapest block, runs first, blocks the most.

  B  seed variance       run ONE config many times and measure the spread. Six
                         prior physics-DR attempts used 3 seeds because 3 seeds
                         was what CPU allowed. This answers the question those
                         attempts could not ask: how many seeds does it take to
                         detect a 5-point crash-rate difference at all?

  C  DR range sweep      mass randomisation swept continuously, several seeds
                         per level. The quadcopter single-axis ablation showed
                         narrow-range mass-only already reproduces nearly the
                         whole effect; this looks for where degradation STARTS,
                         on a task whose answer is not already loaded.

Ordering is by information-per-hour, not by block: A first (it gates others),
then C's cheap end, then B, then C's expensive end. If the machine is taken
down for the motherboard swap mid-run, whatever finished is still coherent.
"""
import itertools, os

OUT = os.path.expanduser("~/code/rl-sim/experiments/campaign/queue.tsv")
FLAT = "Isaac-Velocity-Flat-Anymal-C-v0"
CAM  = "Isaac-Cartpole-Depth-Camera-Direct-v0"  # depth, matching the RealSense D435i in Neel's and Darshan's projects

rows = []
def add(block, task, envs, seed, iters, extra="", note=""):
    rows.append((block, task, str(envs), str(seed), str(iters), extra, note))

# ---- Block A: the Phase 0 gate -------------------------------------------
# Two arms so the camera cost is isolated: same task, same env counts, with
# and without the camera observation. The DIFFERENCE is the answer, not the
# absolute number.
for envs in (64, 128, 256, 512, 1024, 2048):
    add("A-cam", CAM, envs, 0, 150, "", f"camera VRAM at {envs} envs")
for envs in (64, 128, 256, 512, 1024, 2048):
    add("A-nocam", "Isaac-Cartpole-Direct-v0", envs, 0, 150, "", f"no-camera control at {envs} envs")

# ---- Block C (cheap end): does mass DR hurt at all? -----------------------
# 0.0 is the no-DR reference every comparison needs.
CHEAP_LEVELS = [0.0, 1.0, 3.0, 5.0]
for lvl, seed in itertools.product(CHEAP_LEVELS, range(3)):
    ov = f"env.events.add_base_mass.params.mass_distribution_params=[-{lvl},{lvl}]"
    add("C-coarse", FLAT, 4096, seed, 600, ov, f"mass DR +/-{lvl}kg seed {seed}")

# ---- Block B: how many seeds does this question actually need? ------------
for seed in range(30):
    add("B-seeds", FLAT, 4096, seed, 1000, "", f"seed-variance replicate {seed}")

# ---- Block C (fine): where does degradation start? -----------------------
FINE_LEVELS = [0.5, 2.0, 4.0, 7.0, 10.0]
for lvl, seed in itertools.product(FINE_LEVELS, range(5)):
    ov = f"env.events.add_base_mass.params.mass_distribution_params=[-{lvl},{lvl}]"
    add("C-fine", FLAT, 4096, seed, 1000, ov, f"mass DR +/-{lvl}kg seed {seed}")

with open(OUT, "w") as f:
    f.write("id\tblock\ttask\tenvs\tseed\titers\textra\tnote\n")
    for i, r in enumerate(rows):
        f.write(f"{i:04d}\t" + "\t".join(r) + "\n")

print(f"{len(rows)} experiments -> {OUT}")
from collections import Counter
for b, n in Counter(r[0] for r in rows).items():
    print(f"  {b:10s} {n:3d}")
