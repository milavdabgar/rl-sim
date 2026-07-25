"""
Isolates the effect of the NEW realistic additions (per-channel observation
noise, action latency) on the pendulum policy, independent of physics
randomization.

Why this exists: rlsim/train_pendulum_dr.py's own `robustness_sweep()`
uses `fixed_params_env()`, which only mutates mass/damping/friction/gear -
it never applies observation noise or action latency. So its "unchanged
1000/1000 at every corner" result (checked 2026-07-25 against
runs/ppo_invpend_dr_realistic_run1/) doesn't actually test whether the new
per-channel noise (rlsim/train_pendulum_dr.py's OBS_NOISE_STD) or action
latency (ACTION_LATENCY_RANGE) change anything - it's the same physics-only
test the original (pre-realistic) run also passed perfectly. Not trusting
that as evidence about the realistic-pass additions; this script tests
them directly instead, holding physics at nominal so noise/latency is the
only thing varying.

Run: ./scripts/run.sh python -m rlsim.eval_pendulum_noise_latency
"""

import argparse
import json

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rlsim.domain_randomization import DomainRandomizationWrapper
from rlsim.train_pendulum_dr import ENV_ID, OBS_NOISE_STD

# Fixed (single-value) latency test points - NOT the (0,2) resampled range
# used in training, so each point isolates one specific delay.
LATENCY_POINTS = [0, 1, 2]
NOISE_ON_OFF = [False, True]


def make_fixed_noise_latency_env(noise_on: bool, latency: int, seed=None):
    env = gym.make(ENV_ID)
    return DomainRandomizationWrapper(
        env,
        mass_range=(1.0, 1.0),
        damping_range=(1.0, 1.0),
        friction_range=(1.0, 1.0),
        gear_range=(1.0, 1.0),
        obs_noise_std=OBS_NOISE_STD if noise_on else 0.0,
        action_latency_range=(latency, latency),
        seed=seed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="runs/ppo_invpend_dr_realistic_run1/final_model.zip")
    parser.add_argument("--n-episodes", type=int, default=20)
    parser.add_argument("--output", type=str,
                        default="runs/ppo_invpend_dr_realistic_run1/noise_latency_sweep.json")
    args = parser.parse_args()

    model = PPO.load(args.model_path, device="cuda")

    results = []
    for noise_on in NOISE_ON_OFF:
        for latency in LATENCY_POINTS:
            env = make_fixed_noise_latency_env(noise_on, latency, seed=123)
            rewards, lengths = [], []
            for _ in range(args.n_episodes):
                obs, info = env.reset()
                done = False
                ep_reward = 0.0
                steps = 0
                while not done and steps < 1000:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    done = terminated or truncated
                    steps += 1
                rewards.append(ep_reward)
                lengths.append(steps)
            env.close()
            rewards = np.array(rewards)
            r = {
                "noise_on": noise_on,
                "latency_steps": latency,
                "reward_mean": float(rewards.mean()),
                "reward_std": float(rewards.std()),
                "reward_min": float(rewards.min()),
                "reward_max": float(rewards.max()),
                "ep_length_mean": float(np.mean(lengths)),
            }
            results.append(r)
            print(f"  noise_on={noise_on} latency={latency}: "
                  f"mean={r['reward_mean']:.1f} std={r['reward_std']:.1f} "
                  f"min={r['reward_min']:.1f} max={r['reward_max']:.1f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
