"""
Direct causal test of the morphology/stability-margin hypothesis from
the CBF ablation write-up (`results/writeup_draft.md` Section 5.2,
Section 8 item 1). That hypothesis was inferred from cross-task
correlation (Ant exploits, Humanoid/Hopper/HalfCheetah don't) - this
script manipulates ONE variable directly, on ONE task, holding
everything else fixed: Ant-v5's own `healthy_z_range` constructor kwarg
(default (0.2, 1.0) - confirmed via `inspect.signature(AntEnv.__init__)`,
not assumed), which controls how far the torso can move before
`terminate_when_unhealthy` ends the episode.

Tightening this range makes instability more costly (higher effective
"stability margin cost") WITHOUT changing Ant's morphology, reward
function, or action space at all - a single-variable manipulation the
four-task cross-sectional comparison couldn't offer. If the
stability-margin hypothesis is right, the soft_bf jitter-hacking exploit
(soft_bf jitter significantly > baseline jitter, confirmed at n=8 in
the main ablation) should weaken or disappear as the range tightens;
if jitter-hacking persists unchanged, survival cost isn't the mechanism.

Three margin levels:
  - default:  healthy_z_range=(0.20, 1.00) - Ant-v5's own default. Not
    re-run here - the existing `results/ant_barrier_ablation_results.json`
    (n=8) already IS this condition, reused directly rather than
    duplicating compute.
  - medium:   healthy_z_range=(0.35, 0.95) - meaningfully tighter but
    chosen to stay clear of a competent baseline gait's own natural
    z-distribution (sampled from the existing baseline seed-0 checkpoint:
    mean 0.555, 5th percentile 0.422 - medium's floor sits below that,
    so a normally-walking policy shouldn't be constantly at risk).
  - strict:   healthy_z_range=(0.45, 0.85) - tight enough to bite into
    part of baseline's own natural range (5th percentile 0.422 is just
    below this floor), a harder test of whether jitter-hacking survives
    even when ordinary locomotion itself has to work to stay compliant.
Thresholds chosen from actually sampling z-trajectories under the
existing baseline/soft_bf checkpoints (baseline z: min 0.374 max 0.893
mean 0.555 std 0.094; soft_bf z: min 0.257 max 1.008 mean 0.336 std
0.118 - soft_bf's own gait already sits lower and closer to the default
floor than baseline's, consistent with the exploit involving low,
oscillating motion) - not picked blind.

Two conditions only (baseline, soft_bf) - the hard-filter conditions
test a different question (does a filter suppress an exploit that's
present) and aren't needed to test whether the exploit is present at
all under tighter margins.

Run: ./scripts/run.sh python -m rlsim.train_ant_stability_margin \
    --variant soft_bf --margin medium --seed 0
"""
import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rlsim.barrier_shaping import BarrierShapingWrapper

ENV_ID = "Ant-v5"
VARIANTS = ["baseline", "soft_bf"]
MARGINS = {
    "medium": (0.35, 0.95),
    "strict": (0.45, 0.85),
}


def make_env(variant, healthy_z_range):
    def _make():
        env = gym.make(ENV_ID, healthy_z_range=healthy_z_range)
        if variant == "soft_bf":
            env = BarrierShapingWrapper(env)
        return env
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--margin", choices=list(MARGINS.keys()), required=True)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    # ADDED (2026-09-09): default unchanged (preserves old invocations'
    # meaning) -- but SB3 itself warns this small-MLP PPO setup runs poorly
    # on GPU (confirmed directly: "primarily intended to run on the CPU
    # when not using a CNN policy"), and the R9700 this was designed for
    # is physically out of the machine right now (swapped for the RTX 5080
    # yesterday), so this run needs an explicit device choice rather than
    # a hardcoded assert on GPU presence.
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()

    healthy_z_range = MARGINS[args.margin]
    run_name = f"ppo_ant_stability_{args.margin}_{args.variant}_seed{args.seed}"

    device = args.device
    if device == "cuda":
        assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "CPU"
    print(f"Using device: {device} ({device_name}), "
          f"margin={args.margin} (healthy_z_range={healthy_z_range}), "
          f"variant={args.variant}, seed={args.seed}", flush=True)

    train_env = make_vec_env(
        make_env(args.variant, healthy_z_range),
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval on the SAME margin (not the task's true default) - the question
    # here is whether jitter-hacking survives under this training AND
    # deployment condition, not how a margin-trained policy transfers to
    # unconstrained Ant (a different, not-yet-asked question).
    eval_env = make_vec_env(
        make_env("baseline", healthy_z_range), n_envs=1, seed=args.seed + 1000)

    model = PPO(
        "MlpPolicy",
        train_env,
        device=device,
        seed=args.seed,
        verbose=1,
        tensorboard_log="runs/",
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max(5000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
        tb_log_name=run_name,
        progress_bar=False,
    )

    model.save(f"runs/{run_name}/final_model")
    print(f"Done. Logs in runs/{run_name}/ and runs/{run_name}_1 (tensorboard).")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
