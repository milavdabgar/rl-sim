"""
Aggregates the soft-reward vs. hard-filter CBF ablation
(rlsim/train_ant_barrier_ablation.py) across seeds - the actual multi-seed
statistics Milav asked for, not a single-run anecdote per condition.

For each (variant, seed) run, evaluates the final model on PLAIN Ant-v5
(same env every variant is scored on, matching train_ant_barrier_ablation.py's
own eval convention) and reports:
  - task reward (real, unshaped locomotion reward)
  - joint_vel_jitter_std - the SAME metric physics_fidelity_check.py used
    to characterize Milestone 6's original finding, so this is directly
    comparable to that earlier soft_bf-only result.

Then aggregates mean +/- std ACROSS SEEDS per variant (not just within-seed
episode variance) - the statistic that actually answers the research
question, since a single seed's number could be an outlier either way.

Run: ./scripts/run.sh python -m rlsim.eval_ant_ablation --seeds 0 1 2 3
"""

import argparse
import json

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import numpy as np  # noqa: E402
import gymnasium as gym  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rlsim.train_ant_barrier_ablation import VARIANTS  # noqa: E402

ENV_ID = "Ant-v5"


def eval_one_run(model_path, n_episodes=20, max_steps=1000):
    model = PPO.load(model_path, device="cuda")
    env = gym.make(ENV_ID)

    rewards, joint_vel_stds = [], []
    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        qvel_samples = []
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            qvel_samples.append(env.unwrapped.data.qvel[6:].copy())
            done = terminated or truncated
            steps += 1
        rewards.append(ep_reward)
        joint_vel_stds.append(np.std(np.array(qvel_samples)) if qvel_samples else 0.0)
    env.close()

    rewards = np.array(rewards)
    return {
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "joint_vel_jitter_std_mean": float(np.mean(joint_vel_stds)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--output", type=str,
                        default="runs/ant_barrier_ablation_results.json")
    args = parser.parse_args()

    all_results = {}
    for variant in VARIANTS:
        per_seed = []
        for seed in args.seeds:
            model_path = f"runs/ppo_ant_ablation_{variant}_seed{seed}/final_model.zip"
            try:
                r = eval_one_run(model_path, n_episodes=args.n_episodes)
            except FileNotFoundError:
                print(f"  [SKIP] {variant} seed={seed}: model not found yet ({model_path})")
                continue
            r["seed"] = seed
            per_seed.append(r)
            print(f"  {variant} seed={seed}: reward={r['reward_mean']:.1f}+/-{r['reward_std']:.1f} "
                  f"jitter={r['joint_vel_jitter_std_mean']:.3f}")

        if per_seed:
            reward_means = np.array([r["reward_mean"] for r in per_seed])
            jitter_means = np.array([r["joint_vel_jitter_std_mean"] for r in per_seed])
            all_results[variant] = {
                "per_seed": per_seed,
                "n_seeds": len(per_seed),
                "reward_across_seeds_mean": float(reward_means.mean()),
                "reward_across_seeds_std": float(reward_means.std()),
                "jitter_across_seeds_mean": float(jitter_means.mean()),
                "jitter_across_seeds_std": float(jitter_means.std()),
            }
            print(f"[{variant}] across {len(per_seed)} seeds: "
                  f"reward={reward_means.mean():.1f}+/-{reward_means.std():.1f}  "
                  f"jitter={jitter_means.mean():.3f}+/-{jitter_means.std():.3f}")
        else:
            all_results[variant] = {"per_seed": [], "n_seeds": 0}

    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
