"""
Go2 counterpart to rlsim/eval_pendulum_noise_latency.py - isolates the
effect of the realistic per-channel observation noise and action latency
from physics randomization, since rlsim/go2_robustness_sweep.py's sweep
(like the pendulum's) uses a plain, non-wrapped eval env and never applies
either. Physics-only sweeps can't tell us whether the new noise/latency
additions matter; this holds physics at nominal and varies only those two.

Run: ./scripts/run.sh python -m rlsim.eval_go2_noise_latency
"""

import argparse
import json

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rlsim.domain_randomization import DomainRandomizationWrapper  # noqa: E402
from rlsim.train_go2 import GO2_OBS_NOISE_STD  # noqa: E402

LATENCY_POINTS = [0, 1, 2]
NOISE_ON_OFF = [False, True]


def make_fixed_noise_latency_env(noise_on: bool, latency: int, seed=None):
    from loco_mujoco.core.wrappers.gymnasium import GymnasiumWrapper
    env = GymnasiumWrapper("UnitreeGo2")
    return DomainRandomizationWrapper(
        env,
        mass_range=(1.0, 1.0),
        damping_range=(1.0, 1.0),
        friction_range=(1.0, 1.0),
        gear_range=(1.0, 1.0),
        obs_noise_std=GO2_OBS_NOISE_STD if noise_on else 0.0,
        action_latency_range=(latency, latency),
        seed=seed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="runs/ppo_go2_dr_realistic_run1/final_model.zip")
    parser.add_argument("--n-episodes", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--output", type=str,
                        default="runs/ppo_go2_dr_realistic_run1/noise_latency_sweep.json")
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
                while not done and steps < args.max_steps:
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
                  f"min={r['reward_min']:.1f} max={r['reward_max']:.1f} "
                  f"ep_len={r['ep_length_mean']:.1f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
