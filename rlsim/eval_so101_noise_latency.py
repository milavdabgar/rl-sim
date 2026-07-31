"""
Cheap pre-check (2026-07-30) before building the full world-model +
curriculum-DR pipeline for SO-101: does action latency actually hurt the
reach task at all? The rotary pendulum is a fast, unstable dynamical
system where latency is obviously punishing; reach is a much more
forgiving, quasi-static task, and it isn't obvious a priori that a few
control steps of command delay meaningfully degrades it. If it doesn't,
"generalizes the latency-robustness recipe to a second embodiment" isn't a
meaningful test on this specific task.

Same pattern as rlsim/eval_pendulum_noise_latency.py and
rlsim/eval_go2_noise_latency.py: take an ALREADY-TRAINED policy that never
saw latency during training (runs/ppo_so101_reach_run1, 90% success, no
DR) and inject latency post-hoc at eval time only, at a few fixed values -
no retraining needed. This is a fair, harder-than-training test (the
policy has zero opportunity to have learned any compensation), and is
exactly the diagnostic this project has used before to find real
collapses cheaply (pendulum's noise+latency=2 finding) before committing
to a full retraining investigation.

Physics held at nominal throughout (no DR) - isolates latency specifically,
not entangled with physics randomization.

Run: ./scripts/run.sh python -m rlsim.eval_so101_noise_latency
"""

import argparse
import json

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

import rlsim.so101_env  # noqa: F401 - registers SO101Reach-v0
from rlsim.domain_randomization import DomainRandomizationWrapper

ENV_ID = "SO101Reach-v0"

# Fixed (single-value) latency test points, at this env's 100Hz control
# rate (frame_skip=5, timestep=0.002) - 0/10/20/30ms of command delay.
# Wider than the pendulum's (0,1,2) since reach's shorter 200-step/2s
# episodes give latency less time to compound; worth seeing the trend.
LATENCY_POINTS = [0, 1, 2, 3]


def make_fixed_latency_env(latency: int, seed=None):
    env = gym.make(ENV_ID)
    return DomainRandomizationWrapper(
        env,
        mass_range=(1.0, 1.0),
        damping_range=(1.0, 1.0),
        friction_range=(1.0, 1.0),
        gear_range=(1.0, 1.0),
        obs_noise_std=0.0,
        action_latency_range=(latency, latency),
        seed=seed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="runs/ppo_so101_reach_run1/final_model.zip")
    parser.add_argument("--n-episodes", type=int, default=30)
    parser.add_argument("--output", type=str,
                        default="runs/ppo_so101_reach_run1/latency_sweep.json")
    args = parser.parse_args()

    model = PPO.load(args.model_path, device="cpu")

    results = []
    for latency in LATENCY_POINTS:
        env = make_fixed_latency_env(latency, seed=123)
        rewards, successes, final_dists = [], [], []
        for ep in range(args.n_episodes):
            obs, info = env.reset(seed=1000 + ep)
            done = False
            ep_reward = 0.0
            last_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                last_info = info
                done = terminated or truncated
            rewards.append(ep_reward)
            successes.append(bool(last_info.get("success", False)))
            final_dists.append(float(last_info.get("distance", np.nan)))
        env.close()
        rewards = np.array(rewards)
        r = {
            "latency_steps": latency,
            "latency_ms": latency * 10.0,  # 100Hz control -> 10ms/step
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "reward_min": float(rewards.min()),
            "reward_max": float(rewards.max()),
            "success_rate": float(np.mean(successes)),
            "final_dist_mean": float(np.mean(final_dists)),
        }
        results.append(r)
        print(f"  latency={latency} steps ({r['latency_ms']:.0f}ms): "
              f"reward_mean={r['reward_mean']:.2f} std={r['reward_std']:.2f} "
              f"success_rate={r['success_rate']:.2f} "
              f"final_dist_mean={r['final_dist_mean']:.3f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
