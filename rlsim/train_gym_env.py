"""
Generic PPO/SAC trainer for any Gymnasium-native env, reused across the
foundational RL-for-robotics curriculum (classic control, locomotion,
manipulation) instead of writing a near-duplicate script per environment.

SAC support added 2026-07-25 specifically for the Humanoid-v5 deepening
pass: PPO's 2M-step baseline was honest but modest (see RESEARCH-GOAL.md),
and SAC's off-policy sample efficiency is the standard alternative to try
on high-dimensional continuous-control tasks like Humanoid before
concluding a task is simply hard for RL in general vs. hard for THIS
algorithm specifically.

Run: ./scripts/run.sh python -m rlsim.train_gym_env --env-id Acrobot-v1
     ./scripts/run.sh python -m rlsim.train_gym_env --env-id Humanoid-v5 --algo sac
"""

import argparse
import sys
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

# Registers third-party env IDs (e.g. hover-aviary-v0) as a side effect of
# import. Harmless no-op for plain gymnasium built-in env-ids. Needed here
# (not just in the calling shell) because SubprocVecEnv workers re-import
# this module fresh and only see registrations that happen inside it.
try:
    import gym_pybullet_drones  # noqa: F401,E402
    import rlsim.waypoint_aviary  # noqa: F401,E402
except ImportError:
    pass

try:
    import gymnasium as _gym_for_robotics  # noqa: E402
    import gymnasium_robotics  # noqa: E402
    _gym_for_robotics.register_envs(gymnasium_robotics)
except ImportError:
    pass

import rlsim.so101_env  # noqa: F401,E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--algo", type=str, choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--n-steps", type=int, default=1024,
        help="PPO only: rollout length per env before an update.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--use-sde", action="store_true",
        help="State-dependent exploration - helps on hard-exploration tasks "
             "like MountainCarContinuous where vanilla PPO's per-step "
             "independent Gaussian noise tends to average out to near-zero "
             "net movement instead of discovering a directed strategy. "
             "Also supported by SAC.")
    parser.add_argument("--ent-coef", type=str, default=None,
        help="PPO: float, defaults to 0.0. SAC: float or 'auto' "
             "(SB3's automatic entropy-temperature tuning), defaults to "
             "'auto' - SAC's own default and generally the stronger choice, "
             "unlike PPO where a fixed small/zero coefficient is standard.")
    parser.add_argument("--buffer-size", type=int, default=1_000_000,
        help="SAC only: replay buffer capacity.")
    parser.add_argument("--learning-starts", type=int, default=10_000,
        help="SAC only: random-action warmup steps before training starts.")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--policy", type=str, default="MlpPolicy",
        help="MultiInputPolicy for Dict observation spaces (e.g. "
             "gymnasium-robotics goal-based hand-manipulation envs).")
    args = parser.parse_args()

    safe_env_name = args.env_id.replace("/", "_").replace("-", "_").lower()
    run_name = args.run_name or f"{args.algo}_{safe_env_name}_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), "
          f"env={args.env_id}, algo={args.algo}")

    # SAC is off-policy (replay buffer + gradient updates per env step) -
    # the standard usage pattern is far fewer parallel envs than PPO's
    # on-policy rollout collection; default down unless the caller
    # overrides --n-envs explicitly.
    n_envs = args.n_envs
    if args.algo == "sac" and "--n-envs" not in sys.argv:
        n_envs = 1

    train_env = make_vec_env(
        args.env_id,
        n_envs=n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )
    eval_env = make_vec_env(args.env_id, n_envs=1, seed=args.seed + 1000)

    if args.algo == "ppo":
        ent_coef = float(args.ent_coef) if args.ent_coef is not None else 0.0
        model = PPO(
            args.policy,
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            use_sde=args.use_sde,
            ent_coef=ent_coef,
        )
    else:
        ent_coef = args.ent_coef if args.ent_coef is not None else "auto"
        if ent_coef not in ("auto",) and not ent_coef.startswith("auto_"):
            ent_coef = float(ent_coef)
        model = SAC(
            args.policy,
            train_env,
            device=device,
            seed=args.seed,
            verbose=1,
            tensorboard_log="runs/",
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            use_sde=args.use_sde,
            ent_coef=ent_coef,
        )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"runs/{run_name}/best_model",
        log_path=f"runs/{run_name}/eval",
        eval_freq=max(5000 // n_envs, 1),
        n_eval_episodes=args.eval_episodes,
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
