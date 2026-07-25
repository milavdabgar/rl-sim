"""
Stage 3 (sim-to-real roadmap) prep: PPO on the real Unitree Go2 model via
loco-mujoco's GymnasiumWrapper/RLFactory (already verified working -
see RESEARCH-GOAL.md). Domain-randomized using the same generic wrapper
built for the pendulum (Stage 1) and reused here unchanged, per the
roadmap's "write once, reuse across every hardware target" plan.

Directly informed by the Milestone 6 (barrier_shaping) transfer-failure
finding: this trains vanilla locomotion first (no reward shaping added),
matching Ant-v5's own baseline treatment there - any future barrier-style
shaping experiment on Go2 should be compared against *this* baseline, not
assumed to help.

Run: ./scripts/run.sh python -m rlsim.train_go2
"""

import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rlsim.domain_randomization import DomainRandomizationWrapper

# UnitreeGo2's 38-dim obs (verified 2026-07-25 via a direct reset() call:
# joint angles/velocities are 0 at rest except the resting hip/thigh/calf
# pose, matching this layout exactly):
#   [0]      base height (position-like)
#   [1:5]    base orientation quaternion (position-like)
#   [5:17]   12 joint positions (position-like)
#   [17:23]  base linear + angular velocity, 3+3 (velocity-like)
#   [23:35]  12 joint velocities (velocity-like)
#   [35:38]  projected-gravity-style term (non-zero at rest, IMU-derived
#            but not a raw rate) - given a small-to-medium noise between
#            the position and velocity scales.
# Same literature-grounded position/velocity split used for the pendulum
# (encoder position ~0.01 rad vs. velocity ~0.2 rad/s) - the Go2 has many
# more channels of each kind, so this is expressed as an array instead of
# a single position/velocity pair.
GO2_OBS_NOISE_STD = np.concatenate([
    np.full(1, 0.01),    # height
    np.full(4, 0.01),    # quaternion
    np.full(12, 0.01),   # joint positions
    np.full(6, 0.2),     # base lin+ang velocity
    np.full(12, 0.2),    # joint velocities
    np.full(3, 0.05),    # projected-gravity term
])
# 0-2 control-step command delay, same reasoning as the pendulum track -
# real actuator/serial links never apply a command instantaneously.
GO2_ACTION_LATENCY_RANGE = (0, 2)


def make_env(domain_rand=True, seed=None):
    def _make():
        from loco_mujoco.core.wrappers.gymnasium import GymnasiumWrapper
        env = GymnasiumWrapper("UnitreeGo2")
        if domain_rand:
            env = DomainRandomizationWrapper(
                env,
                mass_range=(0.8, 1.2),
                damping_range=(0.7, 1.3),
                friction_range=(0.7, 1.3),
                gear_range=(0.9, 1.1),
                obs_noise_std=GO2_OBS_NOISE_STD,
                action_latency_range=GO2_ACTION_LATENCY_RANGE,
                seed=seed,
            )
        return env
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-domain-rand", action="store_true")
    args = parser.parse_args()

    domain_rand = not args.no_domain_rand
    run_name = args.run_name or f"ppo_go2_{'dr' if domain_rand else 'baseline'}_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), domain_rand={domain_rand}")

    train_env = make_vec_env(
        make_env(domain_rand=domain_rand, seed=args.seed),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always plain (no randomization) so runs with/without --no-domain-rand
    # are scored on the same nominal-physics metric.
    eval_env = make_vec_env(make_env(domain_rand=False, seed=args.seed + 1000), n_envs=1)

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
        eval_freq=max(5000 // args.n_envs, 1),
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
    print(f"Done. Logs in runs/{run_name}/ and runs/{run_name}_1 (tensorboard).")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
