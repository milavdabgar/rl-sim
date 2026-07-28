"""
Experiment (2026-07-28): does a *recurrent* policy (LSTM hidden state,
carried across steps within an episode) close the action-latency POMDP
gap that plain action-history and oracle delay-value exposure only
partially closed?

Context (see RESEARCH-GOAL.md, "Literature anchor for the action-latency
thread"): `latency_only_history_fix` (fixed-length action history appended
to the observation) barely moved the needle (upright_frac 0.02-0.10 vs.
`latency_only`'s 0.00-0.03). `latency_only_oracle_fix` (history + the
*true* sampled delay value, which real hardware can't self-report) tests
whether the missing ingredient really is the delay value - not a
deployable fix, an ablation. Checking the actual literature (Time-in-State
RL, CoRL 2020; the Jan 2026 survey arXiv:2602.00399) confirmed both of
those replicate five-year-old results; the real open family per that
survey is (2) recurrent policies with learned memory and (3)
predictor/belief-based methods, inferring the *unknown*, time-varying
delay from experience rather than being handed it.

This is that experiment: an LSTM-based policy trained on the exact same
`latency_only` setting (raw noisy-latency observations, NO action-history
or oracle augmentation - `expose_action_history=False,
expose_latency_value=False`), so any improvement over `latency_only`'s
upright_frac has to come from the hidden state learning to track/infer
the pending action queue and delay itself, not from being fed it
explicitly.

Why RecurrentPPO (sb3-contrib) instead of a recurrent SAC: SAC is
off-policy and samples i.i.d. transitions from a replay buffer, which
breaks the temporal continuity a recurrent hidden state depends on -
correctly supporting that needs a sequence-chunked replay buffer with
burn-in (R2D2-style), which is real engineering beyond a "next few days"
diagnostic. RecurrentPPO's on-policy rollout buffer already preserves
episode order, so the LSTM hidden state means what it should without
extra machinery - the correct tool for testing recurrence specifically,
not a downgrade.

IMPORTANT correctness note: stable-baselines3's stock `EvalCallback` /
`evaluate_policy` do NOT thread `lstm_states`/`episode_start` through
`model.predict()` - confirmed by reading the installed source
(`inspect.getsource` shows no `lstm_states` handling). Using them as-is
against a recurrent policy would silently evaluate it memorylessly (fresh
hidden state every call), defeating the entire point of this experiment
without erroring. Both the training-time eval callback and the final
robustness sweep below are therefore custom, hand-written to carry state
across steps correctly - not reusing `EvalCallback`/`robustness_sweep`
from train_rotary_pendulum.py.

Both seed 0 and seed 1 (2M steps each) landed solidly above the 0.00-0.03
floor every non-recurrent mode was pinned at (seed 0: sweep 0.00-0.11,
nominal 0.086; seed 1: sweep 0.08-0.11, nominal 0.11) - confirmed real,
not one lucky seed (see RESEARCH-GOAL.md). `--continue-from` (same
pattern as the SAC diag script) lets either seed's run be extended past
2M now that seed-variance is resolved and extending is well-motivated.

Run: ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_recurrent
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_recurrent --seed 1
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_recurrent --smoke-test
     ./scripts/run.sh python -m rlsim.diag_rotary_pendulum_recurrent \\
         --continue-from runs/<run_name>/final_model.zip --target-timesteps 4000000
"""

import argparse
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import rlsim.rotary_pendulum_env  # noqa: F401,E402
from rlsim.domain_randomization import DomainRandomizationWrapper
from rlsim.train_rotary_pendulum import (
    ACTION_LATENCY_RANGE,
    DAMPING_RANGE,
    ENV_ID,
    GEAR_RANGE,
    MASS_RANGE,
    fixed_params_env,
)

NO_OP_RANGE = (1.0, 1.0)

# Same latency_only setting as diag_rotary_pendulum_noise_only.py's
# "latency_only" mode: obs noise off, action latency on, NO explicit
# history/oracle augmentation - the LSTM has to do the work itself.
TRAIN_KWARGS = dict(
    mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
    friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
    obs_noise_std=0.0, action_latency_range=ACTION_LATENCY_RANGE,
    expose_action_history=False, expose_latency_value=False,
)
# Eval/sweep convention matches every other track here: nominal physics,
# no noise, no latency - only the training env carries the DR.
EVAL_KWARGS = dict(
    mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
    friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
    obs_noise_std=0.0, action_latency_range=None,
    expose_action_history=False, expose_latency_value=False,
)


def make_env(seed=None):
    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(env, seed=seed, **TRAIN_KWARGS)
    return _make


def make_eval_env():
    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(env, **EVAL_KWARGS)
    return _make


def recurrent_eval_episodes(model, env, n_episodes, deterministic=True):
    """Correct recurrent-policy eval loop: threads lstm_states and
    episode_start through model.predict() across steps, unlike the stock
    EvalCallback/evaluate_policy/robustness_sweep (none of which support
    this - see module docstring). `env` must be a single-env VecEnv
    (n_envs=1), matching this project's existing eval-env convention.
    """
    rewards, upright_fracs = [], []
    for _ in range(n_episodes):
        obs = env.reset()
        lstm_states = None
        episode_start = np.ones((1,), dtype=bool)
        ep_reward, n_upright, n_steps, done = 0.0, 0, 0, False
        while not done:
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_start,
                deterministic=deterministic,
            )
            obs, reward, done_arr, info = env.step(action)
            done = bool(done_arr[0])
            episode_start = done_arr
            ep_reward += float(reward[0])
            n_upright += int(info[0]["upright"])
            n_steps += 1
        rewards.append(ep_reward)
        upright_fracs.append(n_upright / n_steps)
    return rewards, upright_fracs


class RecurrentEvalCallback(BaseCallback):
    """Minimal from-scratch replacement for SB3's EvalCallback, correct
    for recurrent policies (see module docstring for why the stock one
    can't be reused as-is). Saves best_model.zip whenever mean eval
    reward improves.
    """

    def __init__(self, eval_env, best_model_save_path, eval_freq,
                 n_eval_episodes=10, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_mean_reward = -float("inf")

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            rewards, upright_fracs = recurrent_eval_episodes(
                self.model, self.eval_env, self.n_eval_episodes)
            mean_reward = float(np.mean(rewards))
            mean_upright = float(np.mean(upright_fracs))
            if self.verbose:
                print(f"Eval num_timesteps={self.num_timesteps}, "
                      f"episode_reward={mean_reward:.2f}, "
                      f"upright_frac={mean_upright:.2f}")
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(f"{self.best_model_save_path}/best_model")
        return True


def robustness_sweep_recurrent(model, n_episodes=10):
    """Same held-out-corner convention as train_rotary_pendulum.robustness_sweep
    (fixed mass/damping/gear corners, not just nominal), but with correct
    lstm_states/episode_start threading for a recurrent policy - see
    module docstring for why the original can't be reused here."""
    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    points = [
        {"mass": levels["mass"][0], "damping": levels["damping"][0], "gear": levels["gear"][0]},
        {"mass": levels["mass"][1], "damping": levels["damping"][1], "gear": levels["gear"][1]},
        {"mass": levels["mass"][2], "damping": levels["damping"][2], "gear": levels["gear"][2]},
        {"mass": levels["mass"][0], "damping": levels["damping"][2], "gear": levels["gear"][0]},
        {"mass": levels["mass"][2], "damping": levels["damping"][0], "gear": levels["gear"][2]},
    ]
    results = []
    for point in points:
        env = gym.make(ENV_ID)
        env = fixed_params_env(
            env, mass_scale=point["mass"], damping_scale=point["damping"],
            gear_scale=point["gear"],
        )
        vec_env = make_vec_env(lambda: env, n_envs=1)
        rewards, upright_fracs = recurrent_eval_episodes(model, vec_env, n_episodes)
        vec_env.close()
        results.append({
            "point": point,
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
            "upright_frac_mean": float(np.mean(upright_fracs)),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0,
        help="First recurrent run (seed 0) showed a noisy, non-monotonic "
             "upright_frac (0.04-0.12 band) despite a clean monotonic "
             "reward climb - a second seed distinguishes 'recurrence "
             "genuinely helps but is unstable' from 'this one run got "
             "lucky/unlucky' before investing in longer training.")
    parser.add_argument("--smoke-test", action="store_true",
        help="Tiny run (a few thousand steps) to catch integration bugs "
             "before committing hours of GPU time - not a real result.")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Path to a saved model .zip to resume from (e.g. a "
             "final_model.zip or best_model.zip from a completed/killed "
             "run) - reuses already-paid compute instead of restarting at "
             "step 0. Only the remaining steps (--target-timesteps minus "
             "the checkpoint's num_timesteps) are run, same convention as "
             "diag_rotary_pendulum_noise_only.py's --continue-from.")
    args = parser.parse_args()
    target_timesteps = 8_000 if args.smoke_test else args.target_timesteps

    run_name = f"ppo_rotarypendulum_noiseonly_latency_only_recurrent_seed{args.seed}_{int(time.time())}"
    assert torch.cuda.is_available(), "GPU not available"
    device = "cuda"

    train_env = make_vec_env(make_env(seed=args.seed), n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_eval_env(), n_envs=1)

    if args.continue_from:
        model = RecurrentPPO.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from} "
              f"(num_timesteps={model.num_timesteps})")
    else:
        model = RecurrentPPO(
            "MlpLstmPolicy",
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            n_steps=1024,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
        )

    eval_callback = RecurrentEvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        eval_freq=max(10_000 // 4, 1) if not args.smoke_test else 2_000,
        n_eval_episodes=3 if args.smoke_test else 10,
    )

    remaining_timesteps = (
        target_timesteps - model.num_timesteps if args.continue_from
        else target_timesteps
    )
    model.learn(total_timesteps=remaining_timesteps, callback=eval_callback,
                tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(args.continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running recurrent-aware robustness sweep...")
    sweep_results = robustness_sweep_recurrent(
        model, n_episodes=2 if args.smoke_test else 10)
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f} upright_frac={r['upright_frac_mean']:.2f}")
    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"Done. Logs in runs/{run_name}/")


if __name__ == "__main__":
    main()
