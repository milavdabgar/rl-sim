"""Direct physical verification of agy's claimed jump PPO checkpoint
(/home/milav/logs/ainex_ppo_jump/model_9999.pt) -- reward numbers (airborne=2.27,
jump_height=0.30, base_contact fall_rate~5%) look strikingly different from every jump
attempt in this project's own history (airborne was EXACTLY 0.0 across every prior design).
Given this project's repeated pattern of misleading aggregate rewards (static-crouch hacks,
a 0.5cm-above-standing "jump" threshold found elsewhere in this same handoff), verify with
real physics before trusting the numbers: raw root height, vertical velocity, and foot
contact force over an actual rollout.
"""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-v0")
parser.add_argument("--checkpoint", type=str, default="/home/milav/logs/ainex_ppo_jump/model_9999.pt")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=400)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym
import ainex_register
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

ainex_register.register()

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
# Exact reward config from train_ppo_jump.py, so the checkpoint's own observation/action
# space and training conditions match what it was actually trained under.
env_cfg.rewards.jump_height.weight = 10.0
env_cfg.rewards.airborne.weight = 10.0
env_cfg.rewards.jump_max_height.weight = 5.0
env_cfg.rewards.jump_velocity_gated.weight = 5.0
env_cfg.rewards.feet_air_time.weight = 0.0
env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.0
env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0

env = gym.make(args_cli.task, cfg=env_cfg, num_envs=args_cli.num_envs)
env = RslRlVecEnvWrapper(env)

runner_cfg = RslRlOnPolicyRunnerCfg(
    num_steps_per_env=24,
    max_iterations=10000,
    save_interval=500,
    experiment_name="ainex_ppo_jump",
    run_name="run_1",
    policy={"class_name": "ActorCritic", "activation": "elu", "actor_hidden_dims": [512, 256, 128], "critic_hidden_dims": [512, 256, 128]},
    algorithm={"class_name": "PPO", "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2, "entropy_coef": 0.01, "num_learning_epochs": 5, "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0},
)

runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.device)
runner.load(args_cli.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)

robot = env.unwrapped.scene["robot"]
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
foot_ids, foot_names = contact_sensor.find_bodies(".*ank_roll_link")
print(f"[VERIFY] foot body names: {foot_names}", flush=True)
print(f"[VERIFY] standing height reference (from config): 0.28", flush=True)

obs = env.get_observations()
heights, vzs, forces = [], [], []

with torch.inference_mode():
    for i in range(args_cli.steps):
        actions = policy(obs)
        obs, _, dones, _ = env.step(actions)
        h = robot.data.root_pos_w[:, 2].clone()
        vz = robot.data.root_lin_vel_w[:, 2].clone()
        f = contact_sensor.data.net_forces_w[:, foot_ids]
        total_force = torch.sum(torch.norm(f, dim=-1), dim=-1)
        heights.append(h.cpu())
        vzs.append(vz.cpu())
        forces.append(total_force.cpu())
        if i % 50 == 0:
            print(f"[VERIFY] step {i}  mean_h={h.mean():.4f}  max_h={h.max():.4f}  "
                  f"mean_vz={vz.mean():.4f}  mean_force={total_force.mean():.4f}", flush=True)

heights = torch.stack(heights)
vzs = torch.stack(vzs)
forces = torch.stack(forces)

print("\n[VERIFY] === Raw physical measurements ===", flush=True)
print(f"Root height  -- mean: {heights.mean():.4f}  std: {heights.std():.4f}  "
      f"min: {heights.min():.4f}  max: {heights.max():.4f}", flush=True)
print(f"Vertical vel -- mean: {vzs.mean():.4f}  std: {vzs.std():.4f}  "
      f"max(+): {vzs.max():.4f}  max(-): {vzs.min():.4f}", flush=True)
print(f"Foot force   -- mean: {forces.mean():.4f}  "
      f"frac steps < 5N (airborne-like): {(forces < 5.0).float().mean()*100:.2f}%", flush=True)

median_h = heights.median(dim=0).values
peak_excess = (heights - median_h.unsqueeze(0)).max(dim=0).values
print(f"\nPer-env peak height above own median -- mean: {peak_excess.mean():.4f}  "
      f"max: {peak_excess.max():.4f}", flush=True)
print(f"Envs with peak excess > 0.03m (plausible small hop): "
      f"{(peak_excess > 0.03).float().mean()*100:.1f}%", flush=True)
print(f"Envs with peak excess > 0.10m (clear jump): "
      f"{(peak_excess > 0.10).float().mean()*100:.1f}%", flush=True)

env.close()
simulation_app.close()
