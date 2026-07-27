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

`--mode latency_only_history_fix` tested the "obvious" fix: append the
recent raw-action queue to the observation
(DomainRandomizationWrapper(expose_action_history=True)) so the policy
can see what's pending. Result: barely moved the needle (upright_frac
0.02-0.10 vs. latency_only's 0.00-0.03) - still essentially total
failure. Action history alone doesn't restore the Markov property: two
different active per-episode latency values can produce the same
(state, action-history) tuple but different next states, since the
latency VALUE itself is never observed.

`--mode latency_only_oracle_fix` tests that directly: same setup plus
expose_latency_value=True (the current episode's sampled delay,
normalized, appended as an extra scalar). Not a realistic sim-to-real
fix (real hardware doesn't report its own command latency) - an oracle
ablation to check whether the missing ingredient really is the delay
value, before concluding this needs a different approach entirely
(e.g. recurrence, or accepting narrower latency ranges).

Run: ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode both
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode obs_only
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode latency_only
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode latency_only_history_fix
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_noise_only --mode latency_only_oracle_fix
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

MODES = ("both", "obs_only", "latency_only",
         "latency_only_history_fix", "latency_only_oracle_fix")

# Per-mode training-time settings. expose_action_history/expose_latency_value
# describe the observation augmentation; the eval/sweep envs below reuse
# these two (so observation shape matches the trained policy) but always
# zero out obs_noise_std and action_latency_range, since every mode's
# eval/robustness envs are nominal-physics/no-noise/no-latency by
# convention here (only the training env differs by mode).
_SETTINGS = {
    "both": dict(obs_noise_std=OBS_NOISE_STD, action_latency_range=ACTION_LATENCY_RANGE,
                 expose_action_history=False, expose_latency_value=False),
    "obs_only": dict(obs_noise_std=OBS_NOISE_STD, action_latency_range=None,
                      expose_action_history=False, expose_latency_value=False),
    "latency_only": dict(obs_noise_std=0.0, action_latency_range=ACTION_LATENCY_RANGE,
                          expose_action_history=False, expose_latency_value=False),
    "latency_only_history_fix": dict(obs_noise_std=0.0, action_latency_range=ACTION_LATENCY_RANGE,
                                      expose_action_history=True, expose_latency_value=False),
    "latency_only_oracle_fix": dict(obs_noise_std=0.0, action_latency_range=ACTION_LATENCY_RANGE,
                                     expose_action_history=True, expose_latency_value=True),
}


def _wrapper_kwargs(mode, for_eval):
    s = _SETTINGS[mode]
    needs_history_len = s["expose_action_history"] or s["expose_latency_value"]
    return dict(
        mass_range=NO_OP_RANGE,
        damping_range=NO_OP_RANGE,
        friction_range=NO_OP_RANGE,
        gear_range=NO_OP_RANGE,
        obs_noise_std=0.0 if for_eval else s["obs_noise_std"],
        action_latency_range=None if for_eval else s["action_latency_range"],
        expose_action_history=s["expose_action_history"],
        expose_latency_value=s["expose_latency_value"],
        action_history_len=HISTORY_LEN if needs_history_len else None,
    )


def make_env(mode, seed=None):
    kwargs = _wrapper_kwargs(mode, for_eval=False)

    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(env, seed=seed, **kwargs)
    return _make


def make_eval_env(mode):
    """The EvalCallback / robustness-sweep eval env is always nominal
    physics with no noise/latency (same convention as every other mode
    here) - but when the training env's observation space is augmented,
    the eval env's observation space has to match shape, or the loaded
    policy can't be evaluated at all.
    """
    kwargs = _wrapper_kwargs(mode, for_eval=True)
    if not (kwargs["expose_action_history"] or kwargs["expose_latency_value"]):
        return lambda: gym.make(ENV_ID)

    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(env, **kwargs)
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(MODES), default="both")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Path to a saved model .zip to resume from (e.g. a "
             "best_model.zip checkpoint from a run killed mid-training, or "
             "a final_model.zip to extend a completed run further) - "
             "reuses already-paid compute instead of restarting at step 0. "
             "Only the remaining steps (--target-timesteps minus the "
             "checkpoint's num_timesteps) are run.")
    parser.add_argument("--target-timesteps", type=int, default=2_000_000,
        help="Total timesteps the model should have after this run "
             "(not additional steps) - e.g. 4_000_000 to extend a "
             "completed 2M-step run by 2M more via --continue-from.")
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

    remaining_timesteps = (
        args.target_timesteps - model.num_timesteps if args.continue_from
        else args.target_timesteps
    )
    model.learn(total_timesteps=remaining_timesteps, callback=eval_callback,
                tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(args.continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep (physics corners still meaningful even "
          "though this run trained at fixed nominal physics)...")
    eval_kwargs = _wrapper_kwargs(args.mode, for_eval=True)
    sweep_env_wrapper = None
    if eval_kwargs["expose_action_history"] or eval_kwargs["expose_latency_value"]:
        sweep_env_wrapper = lambda env: DomainRandomizationWrapper(env, **eval_kwargs)  # noqa: E731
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
