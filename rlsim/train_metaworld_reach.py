"""
Milestone 4 / Tier 3: PPO on Metaworld manipulation tasks (Sawyer arm),
policy/value nets trained on the AMD GPU. Generalized beyond reach-v3
(the original milestone) via --task-name to reuse for pick-place-v3,
door-open-v3, button-press-v3, etc.

Run: ./scripts/run.sh python -m rlsim.train_metaworld_reach --task-name reach-v3
"""

import argparse
import random
import time

from rlsim.gpu_bootstrap import ensure_gpu_preload

ensure_gpu_preload()  # must happen before `import torch`

import gymnasium as gym  # noqa: E402
import metaworld  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

class RandomTaskOnReset(gym.Wrapper):
    """Resamples the goal position from mt1.train_tasks on every reset().

    Without this, an MT1 env keeps whatever single goal was set at
    construction for its entire lifetime - fine for single-goal RL, but not
    for learning a policy that generalizes across Metaworld's goal
    distribution (the point of the 50-task `train_tasks` list). Found via a
    genuine discrepancy: the first run here showed a clearly improving
    reward curve but only 40% eval success, because each of the 8 parallel
    training envs had frozen onto one of the 50 goals at construction and
    the eval loop sampled from all 50.
    """
    def __init__(self, env, tasks):
        super().__init__(env)
        self.tasks = tasks

    def reset(self, **kwargs):
        self.env.unwrapped.set_task(random.choice(self.tasks))
        return self.env.reset(**kwargs)


def make_env(task_name, seed=None):
    def _make():
        mt1 = metaworld.MT1(task_name, seed=seed)
        env = mt1.train_classes[task_name]()
        env.set_task(random.choice(mt1.train_tasks))
        return RandomTaskOnReset(env, mt1.train_tasks)
    return _make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", type=str, default="reach-v3")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    safe_task = args.task_name.replace("-", "_")
    run_name = args.run_name or f"ppo_metaworld_{safe_task}_{int(time.time())}"

    assert torch.cuda.is_available(), "GPU not available - check LD_PRELOAD fix"
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")

    train_env = make_vec_env(
        make_env(args.task_name, seed=args.seed),
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
    )
    eval_env = make_vec_env(make_env(args.task_name, seed=args.seed + 1000), n_envs=1)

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
