# Isaac Lab campaign — handoff

Written 2026-09-08 by the session that built this. You are picking it up cold;
everything you need is here or linked from here. **Read this whole file before
launching anything.**

---

## What this is

An unattended 2–3 day Isaac Lab experiment campaign on Milav's workstation.
79 experiments in three blocks, all on **built-in Isaac Lab tasks**.

That last constraint is deliberate and you should keep it. Authoring the
rotary-pendulum / SO-101 / quadcopter environments this lab actually wants is
real work with correctness risk, and an unattended multi-day run is the worst
possible place to discover an environment is subtly wrong. Everything queued
uses tasks NVIDIA ships and validates.

## Why these three blocks

The research context is in `~/code/rl-sim/RESEARCH-GOAL.md` (long; read its
"Current status snapshot" section at minimum). The short version:

The standing objective is to prove a latency-robustness recipe (world-model
belief + physics DR + curriculum warm-start) transfers across embodiments.
Pendulum: done. SO-101: closed, genuine negative. Quadcopter: **split** —
latency half clean (Welch p=0.122, Fisher p=0.497), physics-DR half unresolved
after **six** attempts, with two candidate explanations cleanly ruled out.

Every one of those six attempts ran at **1–4 environments, 3 seeds, on CPU**
(~298 steps/s median, measured from 108,699 logged samples). The RTX 5080 now
does **291,048 steps/s at 16,384 envs in 8.2 GB**. The question was never
idea-starved; it was compute-starved.

So:

| block | n | what it answers |
|---|---|---|
| **A** camera VRAM | 12 | The Phase 0 gate. Every throughput figure measured so far is bare locomotion. Two SSIP projects put a RealSense **depth** camera in the loop and nobody has measured what that costs. Two arms — same Cartpole task, same env counts, with and without the depth camera — so the *difference* is the answer. |
| **B** seed variance | 30 | Run one config 30 times, measure spread, compute the n needed to detect a 10% shift at 80% power. Prior attempts used 3 seeds because 3 was affordable. This says what the number should have been. |
| **C** DR range sweep | 37 | Mass randomisation swept 0→10 kg, several seeds per level. The quadcopter single-axis ablation showed narrow-range mass-only already reproduces nearly the whole effect; this looks for where degradation *starts*, on a task whose answer isn't already loaded. |

Block C works because `add_base_mass.params.mass_distribution_params` is a
Hydra-overridable CLI parameter — no code changes needed.

Queue order is by information-per-hour, not by block: A first (it gates the
others), then C's cheap end, then B, then C's fine sweep. If the machine goes
down mid-run, whatever finished is still coherent.

---

## Machine state

**The R9700 is physically removed.** Only the RTX 5080 is installed. A new
X870E motherboard arrives in ~2 days and Milav will rebuild with both GPUs —
**expect the machine to go down.** The campaign is built to survive that.

```
GPU     RTX 5080, 15.5 GB usable, driver 595.91.07, CUDA 13.2, sm_120
CPU     Ryzen 5 3600X (6c/12t) — being replaced with a 9950X3D
RAM     60 GB
disk    ~84 GB free — watch this, it is 94% full
```

Two Isaac environments, both working, both verified with real training runs:

| | stable — **use this** | latest — evaluation only |
|---|---|---|
| path | `~/code/rl-sim/venv-isaac` | `~/code/rl-sim/venv-isaac-latest` |
| python | 3.11.16 | 3.12.8 |
| Isaac Sim | 5.1.0.0 | 6.0.1.0 |
| Isaac Lab | 2.3.2 (`~/code/rl-sim/references/IsaacLab`) | 3.0.0-beta2.patch1 (`.../IsaacLab-latest`) |
| torch | 2.7.0+cu128 | 2.11.0+cu130 |

**The campaign uses stable only.** The beta measured no faster (0.62 s/iteration
on both) and carries unresolvable pin conflicts. Don't switch.

### Third environment: Isaac Sim 6.1 / Isaac Lab 3.0.0-EA (added 2026-09-28, evaluation)

| path | python | Isaac Sim | Isaac Lab | torch | rsl-rl |
|---|---|---|---|---|---|
| `~/code/rl-sim/venv-isaac-6` | 3.12.8 | 6.1.0.0 | 3.0.0-EA (`references/IsaacLab-3ea`, a worktree of IsaacLab-latest at tag v3.0.0-EA) | 2.11.0+cu130 (sm_120 OK) | 5.4.1 |

Rebuild: `venv-isaac-6.install.sh` + `venv-isaac-6.constraints.txt` (repo root). Train with
`train_latest.py` (registers our tasks, installs NaN-abort + physics guard); in the queue, add
`STACK=isaac6 physics=isaacsim_physx` (or `physics=newton_mjwarp`) to a row's overrides.
Traps found while building it:
1. Isaac Lab 3's dependencies live in the top-level `isaaclab-dev` project; install it together
   with every `source/*` package in ONE pip command (they depend on each other by name).
2. pip then upgrades llvmlite/click/psutil past Isaac Sim's pins; the constraints file pins them
   back (and numba==0.63.1 to match llvmlite 0.46).
3. `lazy_loader` is required but not declared.
4. `--headless` is gone (headless is the default and the flag is rejected).
5. Training is `scripts/reinforcement_learning/train.py --rl_library rsl_rl`; resume is
   `--checkpoint <path>` (no --resume/--load_run).
6. `isaaclab_tasks.manager_based.locomotion.velocity` moved to `isaaclab_tasks.core.velocity`
   (train_latest.py aliases the old path so shared register modules keep working).
7. Default physics engine is Newton; pass `physics=isaacsim_physx` for PhysX.
Smoke tests (512-1024 envs, sharing the GPU with a training run): Cartpole 0.27 s/it PhysX,
0.20 s/it Newton; LeRobot humanoid 0.90 s/it PhysX, 0.58 s/it Newton. Full A/B: C225/C226.

### Four traps that cost hours — do not re-discover them

1. **`libGLU.so.1`** — Isaac Sim initialises the RTX renderer even with
   `--headless`, and its absence hangs training silently at ~125% CPU with one
   error line and no further output. Already fixed system-wide
   (`libglu1-mesa`). If you rebuild the OS, reinstall it first.
2. **`isaaclab.sh --install` replaces torch.** It runs `uv pip` internally and
   pulled torch 2.14.0+cu130 over the pinned 2.7.0+cu128. Install source
   packages directly with `pip install -e source/<pkg> --no-build-isolation`.
3. **`flatdict 4.0.1` uses `pkg_resources`**, removed in setuptools 81. Pip's
   isolated build env fetches the newest setuptools and fails there while the
   package installs fine outside it. Hence `--no-build-isolation`.
4. **`egl-probe` won't compile** — pulled in by `isaaclab_mimic[all]` →
   `robomimic`. That's the imitation-learning path, not RL. Skip `mimic`.

Also: the bundled torch on a fresh install is **cu126**, whose arch list stops
at `sm_90`. On Blackwell a plain matmul throws a CUDA kernel error. Always
check `'sm_120' in torch.cuda.get_arch_list()`.

---

## Running it

```bash
~/code/rl-sim/experiments/campaign/campaign.sh      # foreground, holds a flock
```

Then make it self-restarting (this has NOT been done yet — you should do it):

```
@reboot sleep 90 && /home/milav/code/rl-sim/experiments/campaign/campaign.sh
*/15 * * * *      /home/milav/code/rl-sim/experiments/campaign/campaign.sh
```

`flock` makes the watchdog a no-op while a run is in flight, so both entries are
safe. State lives in `state/done.txt` (one experiment id per line) — the
orchestrator skips anything listed there, so a kill mid-experiment costs that
one experiment, which is simply re-run.

### Files

```
queue.tsv        79 experiments, generated by build_queue.py
campaign.sh      orchestrator: flock, next-pending, run, commit every 5, report
run_one.sh       one experiment; samples peak VRAM from a background poller
report.sh        regenerates REPORT.md from results.tsv
results.tsv      accumulating results, one row per experiment
REPORT.md        human-readable status — this is what Milav reads
logs/            per-experiment logs, gzipped on success, kept raw on failure
state/done.txt   completion markers
campaign.log     orchestrator timeline
```

**One experiment at a time, deliberately.** Two Isaac Sim processes on a 16 GB
card would contend for VRAM and make every `peak_vram` number meaningless —
and Block A exists precisely to measure peak VRAM. Do not parallelise.

---

## Authorizations and limits

Milav asked for a campaign that "commits time to time and reports you."

**You may commit** `experiments/campaign/` to the `rl-sim` repo automatically —
that is what he asked for, and `campaign.sh` already does it every 5
experiments. Two guards are built in and you should keep them:

- it stages **only** `experiments/campaign`, never `git add -A`
- it **refuses** if the index is already non-empty (other sessions share this
  checkout)

**You may not** commit anything else, or push, without asking.

⚠️ **The lesson that produced this rule:** in the TikZ pipeline, a phase
overwrote 4,576 repairs across 3,610 files that existed only in the working
tree. Nothing was recoverable — no snapshot, no backup, ext4 in-place rewrite.
Anything a later step can destroy must be committed before that step runs.

### Standing constraints from the user

- Never commit outside the campaign directory without an explicit request.
- Never `git add -A`; never blanket `rm`.
- ~9 Claude sessions share this machine; check `git diff --cached` before any
  commit.
- `planning/ssip-forms/data/*.json` contain **aadhaar, bank account and mobile
  numbers**. Extract only technical fields; never print or commit the rest.

---

## Reporting

Milav wants periodic reports. `notify_claude.sh` pastes a file into the
`claude-orchestrator` tmux session:

```bash
~/code/rl-sim/notify_claude.sh /path/to/message.txt
```

Report on: block A's answer as soon as its 12 runs land (it gates two SSIP
projects), block B's seed number once ~10 replicates exist, anything that fails
non-zero, and any thermal or disk anomaly. **Report honestly** — if a block
produces a null result, say so plainly rather than dressing it up.

## What "done" looks like

`state/COMPLETE` exists, 79 rows in `results.tsv`, `REPORT.md` populated, all
of it committed. The three headline numbers Milav is waiting for:

1. **What a depth camera costs per environment** — decides whether Neel's and
   Darshan's SSIP projects can train on the 5080 at all.
2. **How many seeds this class of question needs** — retrospectively sizes six
   prior experiments and prospectively sizes the real physics-DR re-run.
3. **Where mass randomisation starts to degrade performance** — the closest
   available proxy for the question that has been stuck since August.

## Context beyond this file

- `~/code/rl-sim/RESEARCH-GOAL.md` — full research log, source of truth
- `~/code/rl-sim/planning/ssip-forms/*.tex` — the four SSIP proposals
- `~/gpu-bench/` — the hardware benchmarks this campaign builds on
  (`isaac-envscale.txt`, `r9700.json`, `rtx5080.json`, `img-*.txt`)
- The execution plan this campaign implements:
  https://claude.ai/code/artifact/626a0801-f8a8-4d30-a24c-3795f954a9e6
