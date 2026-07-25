"""
Phase 2 research question (2026-07-25, approved by Milav): does replacing
barrier_shaping.py's SOFT reward-shaping term with a HARD, closed-form
discrete-time CBF safety filter (rlsim/hard_barrier_filter.py, adapting
CBF-RL arXiv:2510.14959's technique) eliminate or reduce the joint-jitter
reward-hacking documented in Milestone 6, under matched training
conditions? Four conditions, same PPO hyperparameters/seeds, mirroring
the cbf-rl-navigation-demo repo's own ablation split
(train_naive/train_reward_only/train_filter_only/train_cbf):

  - baseline:           vanilla Ant-v5 reward, no barrier mechanism at all
  - soft_bf:            BarrierShapingWrapper (Milestone 6's original,
                        A*(B+Bdot) added to reward) - the condition that
                        showed joint-jitter reward-hacking
  - hard_filter_only:   HardBarrierFilterWrapper, apply_reward_penalty=False
                        - the hard action-space filter alone, no reward term
  - hard_filter_reward: HardBarrierFilterWrapper, apply_reward_penalty=True
                        - hard filter AND the same soft reward term together
                        (CBF-RL's own "cbf" condition, filter+reward combined)

Multi-seed (not single-run anecdotes, per Milav's explicit requirement):
run this script once per (variant, seed) pair, then aggregate with
rlsim/eval_ant_ablation.py across seeds.

Run: ./scripts/run.sh python -m rlsim.train_ant_barrier_ablation \
    --variant hard_filter_only --seed 1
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
from rlsim.hard_barrier_filter import HardBarrierFilterWrapper

ENV_ID = "Ant-v5"
VARIANTS = ["baseline", "soft_bf", "hard_filter_only", "hard_filter_reward"]


def make_env(variant):
    def _make():
        env = gym.make(ENV_ID)
        if variant == "soft_bf":
            env = BarrierShapingWrapper(env)
        elif variant == "hard_filter_only":
            env = HardBarrierFilterWrapper(env, apply_reward_penalty=False)
        elif variant == "hard_filter_reward":
            env = HardBarrierFilterWrapper(env, apply_reward_penalty=True)
        return env
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    run_name = args.run_name or f"ppo_ant_ablation_{args.variant}_seed{args.seed}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)}), "
          f"variant={args.variant}, seed={args.seed}")

    train_env = make_vec_env(
        make_env(args.variant),
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
    )
    # Eval always on plain Ant-v5 task reward - same metric across all 4
    # variants, the shaping/filter mechanism must never appear in the
    # number used to compare them.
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
