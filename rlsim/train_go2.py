"""
Stage 3 (sim-to-real roadmap) prep: PPO/SAC on real Unitree quadruped/
humanoid models via loco-mujoco's GymnasiumWrapper/RLFactory (already
verified working - see RESEARCH-GOAL.md). Domain-randomized using the
same generic wrapper built for the pendulum (Stage 1) and reused here
unchanged, per the roadmap's "write once, reuse across every hardware
target" plan.

Directly informed by the Milestone 6 (barrier_shaping) transfer-failure
finding: this trains vanilla locomotion first (no reward shaping added),
matching Ant-v5's own baseline treatment there - any future barrier-style
shaping experiment should be compared against *this* baseline, not
assumed to help.

Generalized (2026-07-27) beyond Go2 to UnitreeG1 - Tier 6's "humanoid
locomotion at the Unitree G1/H1 level of ambition" target, confirmed
available in loco-mujoco. Verified directly (not assumed) that G1's
60-dim observation follows the EXACT SAME layout pattern as Go2's 38-dim
one, just scaled to G1's 23 actuated joints instead of Go2's 12: height(1)
+ quat(4) + joint_pos(23) + base_vel(6) + joint_vel(23) + 3-term
gravity-vector = 60. `--algo sac` added given SAC's demonstrated >10x
advantage over PPO on Humanoid-v5 and the rotary pendulum's swing-up task
this same session - both high-DOF balance-critical tasks, the same
category G1 locomotion falls into.

Run: ./scripts/run.sh python -m rlsim.train_go2
     ./scripts/run.sh python -m rlsim.train_go2 --env-id UnitreeG1 --algo sac
"""

import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rlsim.domain_randomization import DomainRandomizationWrapper

# Shared obs layout pattern (verified for both UnitreeGo2 - 12 joints,
# 38-dim - and UnitreeG1 - 23 joints, 60-dim - via direct reset() calls,
# 2026-07-25/27): height(1) + quat(4) + joint_pos(n) + base_vel(6) +
# joint_vel(n) + 3-term gravity-vector. Position-like channels get the
# smaller literature-grounded encoder noise (~0.01 rad), velocity-like
# get the larger one (~0.2 rad/s) - same split used throughout this
# project (pendulum, Go2).
_ROBOT_JOINTS = {"UnitreeGo2": 12, "UnitreeG1": 23}


def _obs_noise_std(n_joints):
    return np.concatenate([
        np.full(1, 0.01),        # height
        np.full(4, 0.01),        # quaternion
        np.full(n_joints, 0.01),  # joint positions
        np.full(6, 0.2),         # base lin+ang velocity
        np.full(n_joints, 0.2),  # joint velocities
        np.full(3, 0.05),        # projected-gravity term
    ])


# 0-2 control-step command delay, same reasoning as the pendulum track -
# real actuator/serial links never apply a command instantaneously.
ACTION_LATENCY_RANGE = (0, 2)


def make_env(env_id="UnitreeGo2", domain_rand=True, seed=None):
    def _make():
        from loco_mujoco.core.wrappers.gymnasium import GymnasiumWrapper
        env = GymnasiumWrapper(env_id)
        if domain_rand:
            n_joints = _ROBOT_JOINTS.get(env_id)
            obs_noise = _obs_noise_std(n_joints) if n_joints else 0.01
            env = DomainRandomizationWrapper(
                env,
                mass_range=(0.8, 1.2),
                damping_range=(0.7, 1.3),
                friction_range=(0.7, 1.3),
                gear_range=(0.9, 1.1),
                obs_noise_std=obs_noise,
                action_latency_range=ACTION_LATENCY_RANGE,
                seed=seed,
            )
        return env
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, default="UnitreeGo2",
                        help="loco-mujoco robot ID, e.g. UnitreeGo2, UnitreeG1")
    parser.add_argument("--algo", type=str, choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--no-domain-rand", action="store_true")
    parser.add_argument("--continue-from", type=str, default=None,
        help="Path to a saved model .zip to continue training from.")
    args = parser.parse_args()

    domain_rand = not args.no_domain_rand
    robot_tag = args.env_id.lower()
    run_name = args.run_name or (
        f"{args.algo}_{robot_tag}_{'dr' if domain_rand else 'baseline'}_{int(time.time())}")

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), "
          f"env_id={args.env_id}, algo={args.algo}, domain_rand={domain_rand}")

    train_env = make_vec_env(
        make_env(env_id=args.env_id, domain_rand=domain_rand, seed=args.seed),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always plain (no randomization) so runs with/without --no-domain-rand
    # are scored on the same nominal-physics metric.
    eval_env = make_vec_env(
        make_env(env_id=args.env_id, domain_rand=False, seed=args.seed + 1000), n_envs=1)

    if args.continue_from:
        cls = PPO if args.algo == "ppo" else SAC
        model = cls.load(args.continue_from, env=train_env, device=device)
        print(f"Continuing training from {args.continue_from}")
    elif args.algo == "ppo":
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
    else:
        model = SAC(
            "MlpPolicy",
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef="auto",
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
        reset_num_timesteps=(args.continue_from is None),
    )

    model.save(f"runs/{run_name}/final_model")
    print(f"Done. Logs in runs/{run_name}/ and runs/{run_name}_1 (tensorboard).")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
