"""
Robustness sweep for the trained Go2 policy (runs/ppo_go2_dr_run1/), the
gap explicitly flagged as missing when that result was first committed.
Same pattern as the pendulum's Stage 1 sweep (rlsim/train_pendulum_dr.py):
evaluate at FIXED, held-out corner/center points of the domain-
randomization range - not the nominal case, and not randomly re-sampled -
so a lucky average can't hide bad worst-case behavior.

Run: ./scripts/run.sh python -m rlsim.go2_robustness_sweep
"""

import argparse
import json

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from rlsim.domain_randomization import fixed_params_env  # noqa: E402
from rlsim.train_go2 import make_env  # noqa: E402

# Matches the ranges actually used to train runs/ppo_go2_dr_run1/
# (rlsim/train_go2.py's make_env default kwargs).
MASS_RANGE = (0.8, 1.2)
DAMPING_RANGE = (0.7, 1.3)
FRICTION_RANGE = (0.7, 1.3)
GEAR_RANGE = (0.9, 1.1)


def robustness_sweep(model, n_episodes=10, max_steps=1000):
    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "friction": [FRICTION_RANGE[0], 1.0, FRICTION_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    # Corners (all-low, all-nominal, all-high) + single-axis extremes -
    # same reasoning as the pendulum sweep: catch worst-case failure modes
    # without the cost of a full 3^4 grid.
    points = [
        {"mass": levels["mass"][0], "damping": levels["damping"][0],
         "friction": levels["friction"][0], "gear": levels["gear"][0]},
        {"mass": levels["mass"][1], "damping": levels["damping"][1],
         "friction": levels["friction"][1], "gear": levels["gear"][1]},
        {"mass": levels["mass"][2], "damping": levels["damping"][2],
         "friction": levels["friction"][2], "gear": levels["gear"][2]},
        {"mass": levels["mass"][0], "damping": levels["damping"][2],
         "friction": levels["friction"][0], "gear": levels["gear"][2]},
        {"mass": levels["mass"][2], "damping": levels["damping"][0],
         "friction": levels["friction"][2], "gear": levels["gear"][0]},
    ]

    results = []
    for point in points:
        env = make_env(domain_rand=False)()
        env = fixed_params_env(
            env,
            mass_scale=point["mass"],
            damping_scale=point["damping"],
            friction_scale=point["friction"],
            gear_scale=point["gear"],
        )
        rewards = []
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward = 0.0
            steps = 0
            while not done and steps < max_steps:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated
                steps += 1
            rewards.append(ep_reward)
        env.close()
        results.append({
            "point": point,
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="runs/ppo_go2_dr_run1/final_model.zip")
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--output", type=str,
                        default="runs/ppo_go2_dr_run1/robustness_sweep.json")
    args = parser.parse_args()

    model = PPO.load(args.model_path, device="cuda")
    results = robustness_sweep(model, n_episodes=args.n_episodes)
    for r in results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
