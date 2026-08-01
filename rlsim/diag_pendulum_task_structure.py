"""
Task-structure isolation test (2026-08-01, Milav's design): the R=delay*omega
crossover sweep (diag_pendulum_latency_crossover.py, see RESEARCH-GOAL.md)
found R correlates with action-latency effect size but doesn't cleanly
explain SO-101's total latency insensitivity even at the lowest R tested
(0.027) - the two knobs (length, inertia) agreed well with each other, but
no point cleanly crossed into non-significance. Leftover hypothesis: maybe
it isn't just R (how unstable the raw dynamics are) - SO-101's tasks had
generous episode time and forgiving success tolerances (recovery slack)
that the pendulum's task structure doesn't share, and that structural
difference is a second necessary condition alongside R, not just a
confound absorbed by R.

This holds R FIXED at 0.278 (the `length_200mm` point from the crossover
sweep: l=0.2, I=8.06e-6 nominal) - deliberately NOT the crossover sweep's
own "nominal" R=0.502 point, because that one (checked against its own
data) never learns to balance at all in 2M steps regardless of latency
(upright_frac ~0.04-0.07 in BOTH latency-OFF/ON - floored, no real skill
for latency to degrade). R=0.278 is the sweep's cleanest high-R case with
a genuine competent baseline (OFF=0.827) that latency substantially wrecks
(ON=0.378, Welch p=2.7e-16) - a real effect for a task-structure change to
shrink or not. That existing run/checkpoint IS this experiment's control
condition, reused directly rather than retrained.

Two SO-101-like task-structure changes, tested in ISOLATION (not combined -
so a positive result is attributable to one specific mechanism), both
starting from the identical R=0.278 physics/latency setup:
  - long_episode: episode length 400->2000 steps (8s->40s @ 50Hz, 5x -
    roughly matching SO-101 reach's own ~7x time-slack ratio). Same
    reward, same physics, same 2M training budget. Tests whether diluting
    a transient latency-induced wobble over a much longer horizon (SAC's
    effective gamma=0.99 horizon is ~100 steps regardless of episode
    length, so this mostly changes what the aggregate upright_frac metric
    sees, not what the policy is pressured to learn moment-to-moment)
    shrinks the OFF/ON gap.
  - forgiving_reward: episode length unchanged (400 steps), but the
    theta^2 cost term gets a 15-degree dead-band (max(0,|theta|-15deg)^2
    instead of theta^2) - reusing this project's own existing 15-degree
    "upright" definition rather than inventing a new number, and matching
    the spirit of SO-101 pick-place's generous success radius. Only the
    positional term changes; velocity/motor/action cost terms are
    untouched. Tests whether not punishing small excursions removes the
    incentive that makes latency costly.

Same eval convention as the crossover sweep throughout: upright_frac
(|theta|<15deg, physics-based, computed identically in every condition so
it stays directly comparable across all three) as the primary metric,
n=60 episodes/condition, Welch's t-test on per-episode upright_frac.

Run: ./scripts/run.sh python -m rlsim.diag_pendulum_task_structure --smoke-test
     ./scripts/run.sh python -m rlsim.diag_pendulum_task_structure
"""

import argparse
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

import gymnasium as gym  # noqa: E402
import rlsim.rotary_pendulum_env  # noqa: F401,E402 - registers RotaryInvertedPendulum-v0
from rlsim.domain_randomization import DomainRandomizationWrapper  # noqa: E402

ENV_ID = "RotaryInvertedPendulum-v0"
NO_OP_RANGE = (1.0, 1.0)
ACTION_LATENCY_RANGE = (0, 2)  # 0-40ms @ 50Hz - unchanged from the crossover sweep

# Fixed physics, R=0.278 - the crossover sweep's `length_200mm` point.
FIXED_L = 0.200
FIXED_I = 8.06e-6

NATIVE_EPISODE_STEPS = 400  # 8s @ 50Hz - pendulum-native, matches the crossover sweep
LONG_EPISODE_STEPS = 2_000  # 40s @ 50Hz - 5x, the long_episode arm
FORGIVING_TOLERANCE_RAD = np.radians(15.0)  # matches the existing "upright" definition

# The control condition (pendulum-native structure at this R) is the
# crossover sweep's own already-completed `length_200mm` run - not
# retrained here. Recorded for reference in the output JSON only.
BASELINE_REFERENCE = {
    "name": "baseline_native_structure", "R": 0.278,
    "run_name": "sac_pendulum_crossover_length_200mm_1785518169",
    "upright_frac_off": 0.8270416666666667, "upright_frac_on": 0.37758333333333327,
    "welch_t": 9.789562399502174, "welch_p": 2.732918884191276e-16,
}

ARMS = [
    {"name": "long_episode", "episode_steps": LONG_EPISODE_STEPS, "theta_tolerance_rad": 0.0},
    {"name": "forgiving_reward", "episode_steps": NATIVE_EPISODE_STEPS, "theta_tolerance_rad": FORGIVING_TOLERANCE_RAD},
]


def make_env(episode_steps, theta_tolerance_rad, action_latency, seed=None):
    def _make():
        env = gym.make(
            ENV_ID, upright_reset_frac=1.0, pendulum_com_m=FIXED_L, pendulum_i_com_swing=FIXED_I,
            episode_steps=episode_steps, theta_tolerance_rad=theta_tolerance_rad,
            max_episode_steps=episode_steps,  # override gym.make's own TimeLimit wrap too - see env docstring
        )
        return DomainRandomizationWrapper(
            env,
            mass_range=NO_OP_RANGE, damping_range=NO_OP_RANGE,
            friction_range=NO_OP_RANGE, gear_range=NO_OP_RANGE,
            obs_noise_std=0.0,
            action_latency_range=ACTION_LATENCY_RANGE if action_latency else None,
            seed=seed,
        )
    return _make


def train_one_arm(arm, target_timesteps, n_envs, smoke_test, continue_from=None):
    run_name = f"sac_pendulum_taskstructure_{arm['name']}_{int(time.time())}"
    print(f"\n=== Training {arm['name']} (episode_steps={arm['episode_steps']}, "
          f"theta_tolerance_rad={arm['theta_tolerance_rad']:.4f}) -> {run_name} "
          f"{'(continuing from ' + continue_from + ')' if continue_from else ''} ===", flush=True)

    train_env = make_vec_env(
        make_env(arm["episode_steps"], arm["theta_tolerance_rad"], action_latency=True, seed=0),
        n_envs=n_envs, vec_env_cls=SubprocVecEnv,
    )
    eval_env = make_vec_env(
        make_env(arm["episode_steps"], arm["theta_tolerance_rad"], action_latency=False, seed=1000), n_envs=1,
    )

    if continue_from:
        model = SAC.load(continue_from, env=train_env, device="cuda")
        print(f"Resumed at num_timesteps={model.num_timesteps}", flush=True)
    else:
        model = SAC(
            "MlpPolicy", train_env, device="cuda", seed=0, verbose=0,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=200 if smoke_test else 10_000,
            batch_size=256, learning_rate=3e-4, gamma=0.99, ent_coef="auto",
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


def eval_latency_off_on(model_path, arm, n_episodes):
    model = SAC.load(model_path, device="cpu")
    results = {}
    for label, action_latency in [("off", False), ("on", True)]:
        env = make_env(arm["episode_steps"], arm["theta_tolerance_rad"], action_latency=action_latency, seed=2000)()
        upright_fracs, rewards = [], []
        for ep in range(n_episodes):
            obs, info = env.reset()
            done = False
            n_upright, n_steps, ep_reward = 0, 0, 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                n_upright += int(info["upright"])
                n_steps += 1
                done = terminated or truncated
            upright_fracs.append(n_upright / n_steps)
            rewards.append(ep_reward)
        env.close()
        results[label] = {
            "upright_frac_mean": float(np.mean(upright_fracs)),
            "upright_frac_std": float(np.std(upright_fracs)),
            "upright_fracs": upright_fracs,
            "reward_mean": float(np.mean(rewards)),
        }

    t, p = stats.ttest_ind(results["off"]["upright_fracs"], results["on"]["upright_fracs"], equal_var=False)
    results["welch_t"] = float(t)
    results["welch_p"] = float(p)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-eval-episodes", type=int, default=60)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default="runs/pendulum_task_structure_results.json")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Resume the NEXT not-yet-completed arm from this checkpoint "
             "instead of training it from scratch. Only applies to the "
             "first arm actually run this invocation.")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"

    all_results = []
    done_names = set()
    try:
        with open(args.output) as f:
            all_results = json.load(f)
            done_names = {r["arm"]["name"] for r in all_results}
            if done_names:
                print(f"Resuming: {len(done_names)} arm(s) already done: {sorted(done_names)}", flush=True)
    except FileNotFoundError:
        pass

    first_remaining = True
    for arm in ARMS:
        if arm["name"] in done_names:
            continue
        print(f"\n{'='*70}\nArm: {arm['name']}  episode_steps={arm['episode_steps']}  "
              f"theta_tolerance_rad={arm['theta_tolerance_rad']:.4f}\n{'='*70}", flush=True)

        continue_from = args.continue_from if first_remaining else None
        first_remaining = False
        run_name, model_path = train_one_arm(
            arm, args.target_timesteps, args.n_envs, args.smoke_test, continue_from=continue_from)

        n_eval_episodes = 2 if args.smoke_test else args.n_eval_episodes
        print(f"Evaluating latency-OFF vs latency-ON ({n_eval_episodes} episodes each)...", flush=True)
        eval_results = eval_latency_off_on(model_path, arm, n_episodes=n_eval_episodes)

        record = {
            "arm": arm, "R": 0.278,
            "run_name": run_name, "model_path": model_path,
            "upright_frac_off": eval_results["off"]["upright_frac_mean"],
            "upright_frac_off_std": eval_results["off"]["upright_frac_std"],
            "upright_frac_on": eval_results["on"]["upright_frac_mean"],
            "upright_frac_on_std": eval_results["on"]["upright_frac_std"],
            "reward_off": eval_results["off"]["reward_mean"],
            "reward_on": eval_results["on"]["reward_mean"],
            "welch_t": eval_results["welch_t"],
            "welch_p": eval_results["welch_p"],
        }
        all_results.append(record)
        print(f"  {arm['name']}: upright_frac OFF={record['upright_frac_off']:.3f} "
              f"ON={record['upright_frac_on']:.3f}  Welch t={record['welch_t']:.2f} p={record['welch_p']:.4f}",
              flush=True)

        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)

        if args.smoke_test:
            break

    print(f"\nDone. Full task-structure results in {args.output}")
    print(f"(Baseline reference, R=0.278 native structure: OFF={BASELINE_REFERENCE['upright_frac_off']:.3f} "
          f"ON={BASELINE_REFERENCE['upright_frac_on']:.3f} p={BASELINE_REFERENCE['welch_p']:.2e})")


if __name__ == "__main__":
    main()
