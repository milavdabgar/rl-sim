"""
Cross-embodiment extension of the action-latency thread to Tier 4 (2026-08-01):
does action latency produce a measurable effect on quadcopter hover control,
the way it did on the rotary pendulum (see RESEARCH-GOAL.md's causal
crossover / task-structure sections) but did NOT on SO-101 manipulation?

This is the "does the precondition even hold" check - the same first step
the pendulum's own action-latency work started with
(`diag_rotary_pendulum_noise_only.py --mode latency_only`) and the one
step that was never established for SO-101 before its cross-embodiment
test concluded null (see RESEARCH-GOAL.md's "Cross-embodiment
generalization test" section - the recipe's precondition, a real
latency-induced gap, was never confirmed there). `HoverAviary` is a much
better candidate than SO-101 for actually showing an effect: it's raw
per-motor RPM control (the policy has full responsibility for attitude
stabilization, no inner-loop assist) at only ctrl_freq=30 (33.3ms/control
step) - fast, continuously-unstable rotational dynamics much closer to
the pendulum's regime than SO-101's quasi-static 100Hz manipulation.

Uses `HoverAviary` directly (already DONE and verified clean here -
Q4 474.18-474.20, zero-variance plateau, RESEARCH-GOAL.md Tier 4 section)
as the training/eval env, PPO (not SAC - the algorithm already confirmed
to solve this env cleanly; introducing an untested algorithm here would
risk the same "floored baseline, comparison is noise not signal" trap
the crossover sweep's own R=0.502 nominal point fell into).

Required a small generalization to `DomainRandomizationWrapper`
(`rlsim/domain_randomization.py`) first: it previously assumed a MuJoCo
model unconditionally, which `HoverAviary` (PyBullet-backed) doesn't
have. Now skips that lookup entirely when all four physics ranges are
the existing NO_OP_RANGE = (1.0, 1.0) convention already used everywhere
else in this project to disable physics randomization - so this script
uses the exact same wrapper, just physics-off, latency-only, same as the
pendulum's original `latency_only` diagnostic.

ACTION_LATENCY_RANGE = (0, 2) control steps at HoverAviary's native
ctrl_freq=30 (0-67ms) - same 0-2-step convention already used for the
pendulum (0-40ms @ 50Hz) and SO-101 (0-20ms @ 100Hz): each embodiment's
OWN native control-step count, not a fixed wall-clock ms figure.

Primary metric: episode reward (HoverAviary's own `max(0, 2-dist^4)`
per-step term, summed over the episode - the same quantity behind the
already-verified "converges to 474" result, so latency-OFF eval reward
is directly comparable to that number). Secondary: mean episode length,
since `_computeTruncated` ends an episode early on instability (drone
flies >1.5m off target or tilts >0.4 rad) - a crash/instability signal
distinct from reward, checked directly rather than trusting reward alone
(this project's standing discipline, per the Metaworld/waypoint-drone
precedent of verifying actual behavior, not just the aggregate number).

Run: ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_latency --smoke-test
     ./scripts/run.sh python -m rlsim.diag_quadcopter_hover_latency
"""

import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from gym_pybullet_drones.envs.HoverAviary import HoverAviary  # noqa: E402
from rlsim.domain_randomization import DomainRandomizationWrapper  # noqa: E402

NO_OP_RANGE = (1.0, 1.0)
ACTION_LATENCY_RANGE = (0, 2)  # 0-67ms @ HoverAviary's native ctrl_freq=30


def make_env(action_latency, seed=None):
    def _make():
        env = HoverAviary()
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=ACTION_LATENCY_RANGE if action_latency else None,
            seed=seed,
        )
    return _make


def train(target_timesteps, n_envs, n_steps, smoke_test, continue_from=None):
    run_name = f"ppo_hover_latency_{int(time.time())}"
    print(f"=== Training quadcopter-hover latency-only diagnostic -> {run_name} "
          f"{'(continuing from ' + continue_from + ')' if continue_from else ''} ===", flush=True)

    train_env = make_vec_env(make_env(action_latency=True, seed=0), n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(make_env(action_latency=False, seed=1000), n_envs=1)

    if continue_from:
        model = PPO.load(continue_from, env=train_env, device="cuda")
        print(f"Resumed at num_timesteps={model.num_timesteps}", flush=True)
    else:
        model = PPO(
            "MlpPolicy", train_env, device="cuda", seed=0, verbose=1,
            tensorboard_log="runs/",
            n_steps=n_steps if not smoke_test else 128,
            batch_size=64,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max((500 if smoke_test else 5000) // n_envs, 1),
        n_eval_episodes=2 if smoke_test else 10,
        deterministic=True,
    )
    target = 2_000 if smoke_test else target_timesteps
    remaining = target - model.num_timesteps if continue_from else target
    model.learn(total_timesteps=remaining,
                callback=eval_callback, tb_log_name=run_name, progress_bar=False,
                reset_num_timesteps=(continue_from is None))
    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()
    return run_name, f"runs/{run_name}/final_model.zip"


def eval_latency_off_on(model_path, n_episodes):
    model = PPO.load(model_path, device="cpu")
    results = {}
    for label, action_latency in [("off", False), ("on", True)]:
        env = make_env(action_latency, seed=2000)()
        rewards, ep_lens = [], []
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward, n_steps = 0.0, 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                n_steps += 1
                done = terminated or truncated
            rewards.append(ep_reward)
            ep_lens.append(n_steps)
        env.close()
        results[label] = {
            "reward_mean": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),
            "rewards": rewards,
            "ep_len_mean": float(np.mean(ep_lens)),
            "ep_len_std": float(np.std(ep_lens)),
        }

    t, p = stats.ttest_ind(results["off"]["rewards"], results["on"]["rewards"], equal_var=False)
    results["welch_t"] = float(t)
    results["welch_p"] = float(p)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--n-eval-episodes", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default="runs/quadcopter_hover_latency_results.json")
    parser.add_argument("--continue-from", type=str, default=None)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"

    run_name, model_path = train(
        args.target_timesteps, args.n_envs, args.n_steps, args.smoke_test,
        continue_from=args.continue_from)

    n_eval_episodes = 2 if args.smoke_test else args.n_eval_episodes
    print(f"Evaluating latency-OFF vs latency-ON ({n_eval_episodes} episodes each)...", flush=True)
    eval_results = eval_latency_off_on(model_path, n_episodes=n_eval_episodes)

    record = {
        "run_name": run_name, "model_path": model_path,
        "action_latency_range": ACTION_LATENCY_RANGE,
        "reward_off": eval_results["off"]["reward_mean"],
        "reward_off_std": eval_results["off"]["reward_std"],
        "reward_on": eval_results["on"]["reward_mean"],
        "reward_on_std": eval_results["on"]["reward_std"],
        "ep_len_off": eval_results["off"]["ep_len_mean"],
        "ep_len_on": eval_results["on"]["ep_len_mean"],
        "welch_t": eval_results["welch_t"],
        "welch_p": eval_results["welch_p"],
    }
    print(f"  reward OFF={record['reward_off']:.1f} (ep_len={record['ep_len_off']:.0f}) "
          f"ON={record['reward_on']:.1f} (ep_len={record['ep_len_on']:.0f})  "
          f"Welch t={record['welch_t']:.2f} p={record['welch_p']:.4f}", flush=True)

    import json
    with open(args.output, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Done. Results in {args.output}")


if __name__ == "__main__":
    main()
