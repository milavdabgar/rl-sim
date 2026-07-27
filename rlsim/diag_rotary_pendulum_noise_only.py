"""
Diagnostic (2026-07-27): isolates whether observation noise + action
latency ALONE (no physics randomization at all) is what prevents SAC from
learning rotary-pendulum swing-up under domain randomization - the piece
not yet isolated after narrowing DAMPING_RANGE didn't fix it
(sac_rotarypendulum_dr_narrowdamping_run1 still showed upright_frac=0.00
everywhere, just with less severe worst-case corner instability).

`--mode both` (the original diagnostic, physics held at a no-op (1.0,
1.0), OBS_NOISE_STD and ACTION_LATENCY_RANGE both on) came back decisive:
upright_frac=0.00 at every sweep point including the exact nominal
physics this run trains at, reward converged and plateaued by ~500k
steps (`sac_rotarypendulum_noiseonly_1785118747` - see RESEARCH-GOAL.md).
Physics randomization is not required to reproduce the failure - the
noise/latency stack alone is sufficient. `--mode latency_only` and
`--mode obs_only` split that stack to find which half is actually
responsible, still with physics held at the same no-op.

Result of the split (2026-07-27, see RESEARCH-GOAL.md): `latency_only`
alone reproduces `both`'s total failure (upright_frac 0.00-0.03
everywhere); `obs_only` alone learns the task fine (upright_frac
0.51-0.92, close to the no-DR baseline). Action latency is the culprit,
not obs noise.

`--mode latency_only_history_fix` tests the principled fix: same
latency-only setup, but DomainRandomizationWrapper(expose_action_history=
True) appends the recent raw-action queue to the observation, so the
policy can see what's pending and compensate, instead of the latency
being a hidden per-episode POMDP variable.

Run: ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode both
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode obs_only
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode latency_only
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode latency_only_history_fix
"""

import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import rlsim.rotary_pendulum_env  # noqa: F401,E402
from rlsim.domain_randomization import DomainRandomizationWrapper
from rlsim.train_rotary_pendulum import (
    ACTION_LATENCY_RANGE,
    ENV_ID,
    OBS_NOISE_STD,
    robustness_sweep,
)

NO_OP_RANGE = (1.0, 1.0)
HISTORY_LEN = ACTION_LATENCY_RANGE[1]


def make_env(mode, seed=None):
    obs_noise_std = OBS_NOISE_STD if mode in ("both", "obs_only") else 0.0
    action_latency_range = (
        ACTION_LATENCY_RANGE
        if mode in ("both", "latency_only", "latency_only_history_fix")
        else None
    )
    expose_action_history = mode == "latency_only_history_fix"

    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE,
            damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE,
            gear_range=NO_OP_RANGE,
            obs_noise_std=obs_noise_std,
            action_latency_range=action_latency_range,
            expose_action_history=expose_action_history,
            action_history_len=HISTORY_LEN if expose_action_history else None,
            seed=seed,
        )
    return _make


def make_eval_env(mode):
    """The EvalCallback / robustness-sweep eval env is always nominal
    physics with no noise/latency (same convention as every other mode
    here) - but when the training env's observation space is augmented
    (latency_only_history_fix), the eval env's observation space has to
    match shape, or the loaded policy can't be evaluated at all.
    """
    if mode != "latency_only_history_fix":
        return lambda: gym.make(ENV_ID)

    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE,
            damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE,
            gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=None,
            expose_action_history=True,
            action_history_len=HISTORY_LEN,
        )
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["both", "obs_only", "latency_only",
                                            "latency_only_history_fix"],
                         default="both")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Path to a saved model .zip to resume from (e.g. a "
             "best_model.zip checkpoint from a run killed mid-training) - "
             "reuses already-paid compute instead of restarting at step 0. "
             "The 2M-step target is unchanged; only the remaining steps "
             "(2_000_000 - checkpoint's num_timesteps) are run.")
    args = parser.parse_args()

    run_name = f"sac_rotarypendulum_noiseonly_{args.mode}_{int(time.time())}"
    assert torch.cuda.is_available(), "GPU not available"
    device = "cuda"

    train_env = make_vec_env(make_env(args.mode, seed=0), n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_eval_env(args.mode), n_envs=1)

    if args.continue_from:
        model = SAC.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from} "
              f"(num_timesteps={model.num_timesteps})")
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            device=device,
            seed=0,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef="auto",
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max(5000 // 4, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    TARGET_TIMESTEPS = 2_000_000
    remaining_timesteps = TARGET_TIMESTEPS - model.num_timesteps if args.continue_from else TARGET_TIMESTEPS
    model.learn(total_timesteps=remaining_timesteps, callback=eval_callback,
                tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(args.continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep (physics corners still meaningful even "
          "though this run trained at fixed nominal physics)...")
    sweep_env_wrapper = None
    if args.mode == "latency_only_history_fix":
        sweep_env_wrapper = lambda env: DomainRandomizationWrapper(  # noqa: E731
            env,
            mass_range=NO_OP_RANGE,
            damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE,
            gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=None,
            expose_action_history=True,
            action_history_len=HISTORY_LEN,
        )
    sweep_results = robustness_sweep(model, env_wrapper=sweep_env_wrapper)
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")
    import json
    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"Done. Logs in runs/{run_name}/")


if __name__ == "__main__":
    main()
