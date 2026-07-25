"""
Milestone 5: reimplementation of Safe-RL-IISc/barrier_shaping's (ICRA 2024)
CBF-inspired reward shaping (see rlsim/barrier_shaping.py), applied to
Ant-v5 and trained on the AMD GPU. Runs a baseline (vanilla Ant reward) and
a barrier-shaped variant with the same seed/hyperparameters for comparison.

Run: ./scripts/run.sh python -m rlsim.train_ant_barrier_shaping --variant baseline
     ./scripts/run.sh python -m rlsim.train_ant_barrier_shaping --variant bf
"""

import argparse
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from rlsim.barrier_shaping import BarrierShapingWrapper

ENV_ID = "Ant-v5"


def make_env(variant):
    def _make():
        env = gym.make(ENV_ID)
        if variant == "bf":
            env = BarrierShapingWrapper(env)
        return env
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "bf"], required=True)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    run_name = args.run_name or f"ppo_ant_{args.variant}_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), variant={args.variant}")

    train_env = make_vec_env(
        make_env(args.variant),
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always uses the plain task reward (info["reward_task"] under bf,
    # or the raw reward under baseline) so both variants are scored on the
    # SAME metric - the shaping term should never appear in the number we
    # compare policies on, only in what the training gradient sees.
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed + 1000)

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
