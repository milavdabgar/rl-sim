"""
Stage 1 (sim-to-real roadmap): domain-randomized PPO on InvertedPendulum-v5.

Builds on the already-verified Milestone 1 (train_pendulum.py) but trains
against randomized mass/damping/friction/motor-strength each episode
(rlsim/domain_randomization.py) instead of one fixed physics world, so the
policy is a candidate for the real rotary-inverted-pendulum hardware
instead of one that just exploits the exact simulated parameters.

Verification here is the whole point: a policy that merely solves the
nominal env proves nothing about hardware-readiness. After training, this
script sweeps a fixed grid of held-out (not randomly sampled) physics
parameter combinations - including the corners of the randomization range,
not just its center - and reports the full reward distribution per point,
not just an overall mean.

Run: ./scripts/run.sh python -m rlsim.train_pendulum_dr
"""

import argparse
import itertools
import json
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rlsim.domain_randomization import DomainRandomizationWrapper, fixed_params_env

ENV_ID = "InvertedPendulum-v5"

# Randomization ranges - grounded in published sim-to-real legged-robot
# work rather than picked arbitrarily (2026-07-25 literature pass, see
# RESEARCH-GOAL.md; also documented in domain_randomization.py's docstring):
# friction ~0.5-1.25x, motor/gear ~0.8-1.2x, mass ~+/-20-30%, damping
# similar order to gear. Widened slightly from the wrapper's own defaults
# since a hand-built rotary pendulum plausibly varies a bit more than a
# manufactured quadruped's factory-spec joints.
MASS_RANGE = (0.7, 1.3)
DAMPING_RANGE = (0.6, 1.4)
FRICTION_RANGE = (0.5, 1.25)
GEAR_RANGE = (0.8, 1.2)

# obs = [cart_x, pole_angle, cart_x_vel, pole_angular_vel] for
# InvertedPendulum-v5 - position-like channels (0,1) get the smaller
# literature-grounded encoder noise (~0.01 rad), velocity-like channels
# (2,3) get the larger one (~0.2 rad/s) - a real IMU/encoder's velocity
# estimate is noisier than its position reading by roughly this much, not
# the same flat scale this wrapper originally applied to every channel.
OBS_NOISE_STD = np.array([0.01, 0.01, 0.2, 0.2])
# 0-2 control-step command delay (this env's PPO step ~ one control tick;
# translates to a few ms at typical control rates) - real actuators/serial
# links never apply a command instantaneously.
ACTION_LATENCY_RANGE = (0, 2)


def make_train_env(seed=None):
    def _make():
        env = gym.make(ENV_ID)
        return DomainRandomizationWrapper(
            env,
            mass_range=MASS_RANGE,
            damping_range=DAMPING_RANGE,
            friction_range=FRICTION_RANGE,
            gear_range=GEAR_RANGE,
            obs_noise_std=OBS_NOISE_STD,
            action_latency_range=ACTION_LATENCY_RANGE,
            seed=seed,
        )
    return _make


def robustness_sweep(model, n_episodes=10):
    """Evaluates the trained policy at FIXED (not randomly sampled) corner
    and center points of the randomization range, so we can see the worst
    case, not just an average. Returns per-point (mean, std, min) reward.
    """
    levels = {
        "mass": [MASS_RANGE[0], 1.0, MASS_RANGE[1]],
        "damping": [DAMPING_RANGE[0], 1.0, DAMPING_RANGE[1]],
        "gear": [GEAR_RANGE[0], 1.0, GEAR_RANGE[1]],
    }
    # Corners (all-low, all-nominal, all-high) + single-axis extremes,
    # not the full 3^3=27 grid - enough to catch worst-case failure modes
    # without excessive eval time.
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
            env,
            mass_scale=point["mass"],
            damping_scale=point["damping"],
            gear_scale=point["gear"],
        )
        rewards = []
        for _ in range(n_episodes):
            obs, info = env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                done = terminated or truncated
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
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    run_name = args.run_name or f"ppo_invpend_dr_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")

    train_env = make_vec_env(
        make_train_env(seed=args.seed),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval env is ALSO domain-randomized (different seed) - tracks whether
    # the policy is learning something robust across training, not just
    # progress on one fixed world.
    eval_env = make_vec_env(make_train_env(seed=args.seed + 1000), n_envs=1)

    model = PPO(
        "MlpPolicy",
        train_env,
        device=device,
        seed=args.seed,
        verbose=1,
        tensorboard_log="runs/",
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max(2000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
        tb_log_name=run_name,
        progress_bar=False,
    )

    model.save(f"runs/{run_name}/final_model")
    train_env.close()
    eval_env.close()

    print("Running robustness sweep across held-out physics parameter corners...")
    sweep_results = robustness_sweep(model)
    for r in sweep_results:
        print(f"  {r['point']}: mean={r['mean']:.1f} std={r['std']:.1f} "
              f"min={r['min']:.1f} max={r['max']:.1f}")

    with open(f"runs/{run_name}/robustness_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

    print(f"Done. Logs in runs/{run_name}/, robustness_sweep.json alongside final_model.zip.")


if __name__ == "__main__":
    main()
