import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
parser.add_argument("--num_envs", type=int, default=4096)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import os
import ainex_register
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

ainex_register.register()

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.rewards.jump_height.weight = 0.0
env_cfg.rewards.airborne.weight = 0.0
env_cfg.rewards.jump_max_height.weight = 0.0
env_cfg.rewards.jump_velocity_gated.weight = 0.0
env_cfg.rewards.feet_air_time.weight = 0.0
env_cfg.rewards.track_lin_vel_xy_exp.weight = 2.0
env_cfg.rewards.track_ang_vel_z_exp.weight = 2.0
env_cfg.rewards.dof_torques_l2.weight = -1e-5
env_cfg.rewards.action_rate_l2.weight = -0.01

env = gym.make(args_cli.task, cfg=env_cfg, num_envs=args_cli.num_envs)
env = RslRlVecEnvWrapper(env)

runner_cfg = RslRlOnPolicyRunnerCfg(
    num_steps_per_env=24,
    max_iterations=10000,
    save_interval=500,
    experiment_name="ainex_ppo_robust",
    run_name="run_1",
    policy={"class_name": "ActorCritic", "activation": "elu", "actor_hidden_dims": [512, 256, 128], "critic_hidden_dims": [512, 256, 128]},
    algorithm={"class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.01, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0},
)

runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir="logs/ainex_ppo_robust", device=env.device)
runner.learn(num_learning_iterations=runner_cfg.max_iterations, init_at_random_ep_len=True)

simulation_app.close()
