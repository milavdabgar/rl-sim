"""Per-step trace of height + foot-force for env 0 only, to inspect the actual temporal
correlation and check if the 5N airborne threshold is appropriate."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
agent_cfg.policy.noise_std_type = "scalar"

env = gym.make(args_cli.task, cfg=env_cfg)

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)

asset = env.unwrapped.scene["robot"]
contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
ank_body_ids, ank_names = contact_sensor.find_bodies(".*ank_roll_link")
print(f"[TRACE] ankle body names matched: {ank_names}", flush=True)

leg_joint_ids, leg_joint_names = asset.find_joints(".*(hip|knee|ank).*")
print(f"[TRACE] leg joints tracked: {leg_joint_names}", flush=True)
joint_limits = asset.data.soft_joint_pos_limits[0, leg_joint_ids]  # [n_joints, 2]

obs = env.get_observations()
print(f"[TRACE] step  height(env0)  vz(env0)  ankle_force(env0)  done  max_joint_limit_violation", flush=True)

with torch.inference_mode():
    for i in range(args_cli.steps):
        actions = policy(obs)
        obs, _, dones, extras = env.step(actions)
        h = asset.data.root_pos_w[0, 2].item()
        vz = asset.data.root_lin_vel_w[0, 2].item()
        f = contact_sensor.data.net_forces_w[0, ank_body_ids]
        total_force = torch.sum(torch.norm(f, dim=-1)).item()
        done0 = bool(dones[0].item())
        jpos = asset.data.joint_pos[0, leg_joint_ids]
        below = torch.clamp(joint_limits[:, 0] - jpos, min=0.0)
        above = torch.clamp(jpos - joint_limits[:, 1], min=0.0)
        max_violation = torch.max(below.max(), above.max()).item()
        if i % 2 == 0 or done0:
            print(f"[TRACE] {i:4d}  {h:7.4f}  {vz:7.4f}  {total_force:9.3f}  done={done0}  "
                  f"joint_limit_violation={max_violation:.4f}", flush=True)
        if i in (14, 16, 18, 20, 22, 24):
            print(f"[TRACE]   -> joint_pos at step {i}: "
                  f"{dict(zip(leg_joint_names, [round(v,3) for v in jpos.tolist()]))}", flush=True)

env.close()
simulation_app.close()
