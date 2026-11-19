# rl-sim

Reinforcement-learning-for-robotics sandbox: simulating locomotion, balancing,
and control tasks (MuJoCo/PyBullet, later Gazebo), trained with PPO/SAC on the
local AMD GPU, with GPU-parallel Isaac Lab work on the local NVIDIA GPU.

## Hardware

- CPU: AMD Ryzen 9 9950X3D, 16 cores / 32 threads. Physics stepping (MuJoCo/
  PyBullet) is CPU-bound — vectorize across cores for throughput, this is
  expected and not a limitation.
- GPU 1: AMD Radeon AI PRO R9700 (gfx1201, RDNA4), 32GB VRAM, ROCm 7.1
  installed system-wide via apt. Used for PyTorch training in `venv` (setup
  below).
- GPU 2: NVIDIA GeForce RTX 5080, 16GB VRAM (added ~Sept 2026). The CUDA GPU
  for Isaac Sim/Isaac Lab (GPU-parallel simulation) and LeRobot work, in the
  `venv-isaac*` / `venv-lerobot` environments - see
  `experiments/campaign/HANDOFF.md` and `planning/GPU_PLAN_2026-11.md`.
  Everything below in "Environment setup" is the AMD/ROCm `venv` only.

## Environment setup

One venv, no conda. The venv is built with `--system-site-packages` so it
reuses the **apt-packaged** `python3-torch-rocm` build (torch 2.9.1+debian),
which has `gfx1201` kernels compiled in (`torch.cuda.get_arch_list()`
includes `gfx1201`). Do not `pip install torch` — the public PyPI/download.pytorch.org
wheels are CUDA-only or a generic ROCm build lacking gfx1201 kernels, and will
silently shadow the working one.

Two gotchas this depends on, both baked into the setup so you don't have to
remember them:

1. **Stray `~/.local` torch.** A user-level pip-installed CUDA torch under
   `~/.local/lib/python3.14/site-packages` can shadow the apt ROCm build when
   `--system-site-packages` is used naively, because venvs include user site
   by default even then. Fixed by `PYTHONNOUSERSITE=1`, baked into
   `venv/bin/activate`.
2. **HIP "invalid argument" on real GPU ops.** `torch.cuda.is_available()`
   and device queries work fine without any fix, but `x.to('cuda')` and other
   real ops fail with `HIP error: invalid argument` unless the system LLVM is
   force-loaded first: `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1`.
   Root cause: torch's bundled/linked LLVM symbols collide with
   `libamd_comgr.so`'s LLVM usage when JIT-compiling HIP blit kernels,
   breaking AMDGPU backend registration. Baked into `rlsim/gpu_bootstrap.py`
   (re-execs the process with the env var set if it's missing) and into
   `scripts/run.sh` for ad-hoc commands.

### Setup from scratch

```bash
python3 -m venv --system-site-packages --without-pip venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel   # must be `python -m pip`,
                                                         # not the `pip` shim in
                                                         # /usr/bin, or PEP 668's
                                                         # externally-managed
                                                         # check misfires
pip install -r requirements.txt
```

(`--without-pip` is needed because this system has no `python3.14-venv`'s
`ensurepip` support installed; pip is instead inherited from the apt
`python3-pip` package via `--system-site-packages`.)

### Running anything that touches the GPU

Either:

```bash
./scripts/run.sh python -m rlsim.train_pendulum
```

or, inside a script, call `rlsim.gpu_bootstrap.ensure_gpu_preload()` before
`import torch`.

### Verifying GPU compute (don't trust `is_available()` alone)

```bash
./scripts/run.sh python -c "
import torch
a = torch.randn(2048, 2048, device='cuda')
b = torch.randn(2048, 2048, device='cuda')
c = a @ b
torch.cuda.synchronize()
print(torch.cuda.get_device_name(0), c.sum().item())
"
```

Verified 2026-07-24: device `AMD Radeon AI PRO R9700`, checksum
`sum=-143709.59375`, `mean=-0.0343, std=45.268` for seed 42, ~1.34ms/iter for
a 2048x2048 matmul.

## What's installed and why

See `requirements.txt`. `gymnasium[mujoco]`, `stable-baselines3`, and
`tensorboard` are pip-installed into the venv. `torch`, `numpy`, and their
transitive deps are **not** pip-installed — they come from apt via
`--system-site-packages` (see above).

## Layout

- `rlsim/gpu_bootstrap.py` — the LD_PRELOAD re-exec fix.
- `rlsim/train_pendulum.py` — Milestone 1: PPO on `InvertedPendulum-v5`.
- `rlsim/train_metaworld_reach.py` — Milestone 4: PPO on Metaworld's
  `reach-v3`, with per-episode goal resampling (`RandomTaskOnReset` —
  needed to actually generalize across the task's goal distribution, see
  RESEARCH-GOAL.md for why).
- `scripts/run.sh` — convenience launcher (venv + LD_PRELOAD).
- `scripts/train_maml_watchdog.sh` — launches `pytorch-maml-rl`'s `train.py`
  and kills+reports it if its metrics stop growing for too long (found a
  real GPU-multi-process stall this was needed for — see RESEARCH-GOAL.md).
- `third_party/pytorch-maml-rl/` — a fork-in-place of
  [tristandeleu/pytorch-maml-rl](https://github.com/tristandeleu/pytorch-maml-rl)
  (commit `21d4ba1`), ported from old `gym`+`mujoco-py` to
  `gymnasium`+native MuJoCo bindings and current PyTorch/Python. Every
  change from upstream is marked in-code with a `PORTED (2026-07-25)` or
  `ADDED (2026-07-25)` comment; full rationale in RESEARCH-GOAL.md. Run with:
  `./scripts/train_maml_watchdog.sh runs/<name> -- --config configs/maml/halfcheetah-vel.yaml --seed 1 --use-cuda`
- Metaworld (`/home/milav/code/Metaworld`, top-level, not inside this repo)
  — installed into this venv with a small pin-relaxation patch committed
  directly in its own git history (not duplicated here). See
  RESEARCH-GOAL.md for what changed and why.
- `rlsim/barrier_shaping.py` — reimplementation (not a port — upstream is
  IsaacGym/CUDA-locked) of `Safe-RL-IISc/barrier_shaping`'s (ICRA 2024)
  CBF-inspired reward-shaping technique, as a generic `gymnasium.Wrapper`.
  `rlsim/train_ant_barrier_shaping.py` — Milestone 6: A/B comparison on
  `Ant-v5` (`--variant baseline|bf`). Result: the technique reproduces
  correctly but doesn't transfer its gains across environments for free —
  see RESEARCH-GOAL.md for the full mechanism (reward hacking via joint
  jitter once the shaping term dominates).
- `assets/so101/` — **tracked** (not gitignored): the MuJoCo asset tree
  `rlsim/so101_env.py` actually loads at runtime, vendored from
  `EE5108-DigitalTwins/lerobot_mujoco_sim`'s `asset/` directory. Copied
  here (rather than left in `references/`, which is gitignored) precisely
  because it's load-bearing — don't let it silently vanish on a fresh
  clone. See RESEARCH-GOAL.md's Tier 5/Stage 2 section for the full story
  (including why that repo's own env wrapper isn't used directly).
- `references/` — **gitignored**, external read-only clones for
  investigation, each with its own `.git`. Re-clone as needed:
  - `barrier_shaping`, `rl-locomotion-cbf`, `APReL` — read for reference
    only, never executed; see RESEARCH-GOAL.md for what was learned from
    each (`git clone https://github.com/Safe-RL-IISc/barrier_shaping`,
    `https://github.com/ansh1113/rl-locomotion-cbf`,
    `https://github.com/Stanford-ILIAD/APReL`).
  - `gym-pybullet-drones` — pip-installed into the venv
    (`pip install references/gym-pybullet-drones`); the installed package
    is what's actually used at runtime, the clone itself is disposable.
    Re-clone from `https://github.com/utiasDSL/gym-pybullet-drones` and
    reinstall if needed.
  - `lerobot_mujoco_sim` — only needed again if extending past the
    `assets/so101/` copy already vendored (e.g. its pick-and-place
    blocks/bin scene, or the tabletop variants). Re-clone from
    `https://github.com/EE5108-DigitalTwins/lerobot_mujoco_sim`.
- `runs/` — tensorboard logs and saved models per run (gitignored).
- `RESEARCH-GOAL.md` — status tracker; only records independently verified
  results, not raw script output.
