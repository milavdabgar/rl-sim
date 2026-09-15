"""Evaluates the behavior-cloned pick-and-place policy (train_bc_pickplace.py) by rolling
it out directly in the simulator -- pure policy(obs) -> action, no IK, no scripted attach,
no frozen locomotion policy for legs. A single unified network for everything. Measures
success rate the same way as pickplace_decoupled_rollout.py for direct comparison against
the ~38-40% hybrid-architecture baseline it was trained to imitate.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-AiNex-PickPlace-v0")
parser.add_argument("--bc_policy", type=str, default="demos/pickplace_bc_policy.pt")
parser.add_argument("--locomotion_checkpoint", type=str, default=None,
                     help="If set, use this frozen locomotion checkpoint for all 24 action dims, "
                          "then override only the arm+gripper dims with the BC policy's prediction "
                          "(requires a BC policy trained with --arm_only). Mirrors the hybrid "
                          "architecture's own division of labor instead of full end-to-end BC.")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=800)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import torch.nn as nn
import gymnasium as gym

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "ainex_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


class BCPolicy(nn.Module):
    def __init__(self, obs_dim=84, action_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.bc_policy, weights_only=False)
policy = BCPolicy(ckpt["obs_dim"], ckpt["action_dim"]).to(device)
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()
arm_only = ckpt.get("arm_only", False)
arm_gripper_idx = ckpt.get("arm_gripper_idx", None)
print(f"[BC-EVAL] Loaded BC policy from {args_cli.bc_policy} (val_loss={ckpt['val_loss']:.6f}, "
      f"trained to epoch {ckpt['epoch']}, arm_only={arm_only})", flush=True)

use_hybrid = args_cli.locomotion_checkpoint is not None
if use_hybrid:
    assert arm_only, "--locomotion_checkpoint requires a BC policy trained with --arm_only"
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env = gym.make(args_cli.task, cfg=env_cfg)

if use_hybrid:
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.policy.noise_std_type = "scalar"
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.locomotion_checkpoint)
    locomotion_policy = runner.get_inference_policy(device=device)
    print(f"[BC-EVAL] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)
    obs_dict = wrapped_env.get_observations()
else:
    obs_dict, _ = env.reset()

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

def mask_arm_from_obs(obs_tensor, idx_list):
    """Matches pickplace_decoupled_rollout.py's masking -- the frozen locomotion policy
    never saw the arm's true (learned-arm-controlled) joint state during its own
    walking-only training, so force it to always perceive those joints as at rest."""
    masked = obs_tensor.clone()
    for idx in idx_list:
        masked[:, 12 + idx] = 0.0  # joint_pos_rel
        masked[:, 36 + idx] = 0.0  # joint_vel_rel
        masked[:, 60 + idx] = 0.0  # last_action
    return masked


heights, obj_heights = [], []
print(f"[BC-EVAL] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        if use_hybrid:
            # locomotion_policy does its own internal obs["policy"] extraction (it expects
            # the dict-like wrapper, not a pre-extracted plain tensor) -- mask the dict
            # in place on a clone, matching pickplace_decoupled_rollout.py's own pattern.
            obs_plain = obs_dict["policy"] if hasattr(obs_dict, "keys") else obs_dict
            masked_dict = obs_dict.clone() if hasattr(obs_dict, "clone") else obs_dict.copy()
            masked_dict["policy"] = mask_arm_from_obs(obs_plain, arm_gripper_idx)
            actions = locomotion_policy(masked_dict)
            actions[:, arm_gripper_idx] = policy(obs_plain)
            obs_dict, _, dones, _ = wrapped_env.step(actions)
        else:
            obs = obs_dict["policy"]
            actions = policy(obs)
            obs_dict, _, terminated, truncated, _ = env.step(actions)
        heights.append(robot.data.root_pos_w[:, 2].clone().cpu())
        obj_heights.append(obj.data.root_pos_w[:, 2].clone().cpu())
        if i % 100 == 0:
            print(f"[BC-EVAL] step {i}  mean_root_h={robot.data.root_pos_w[:, 2].mean():.4f}"
                  f"  mean_obj_h={obj.data.root_pos_w[:, 2].mean():.4f}", flush=True)

heights = torch.stack(heights)
obj_heights = torch.stack(obj_heights)

print("\n[BC-EVAL] === Results ===", flush=True)
print(f"Root height   -- mean: {heights.mean():.4f}", flush=True)
print(f"Object height -- mean: {obj_heights.mean():.4f}  max: {obj_heights.max():.4f}", flush=True)
lifted = (obj_heights > 0.33).any(dim=0)
print(f"Envs with object lifted >3cm at any point: {lifted.float().mean()*100:.2f}% "
      f"({int(lifted.sum())}/{args_cli.num_envs})", flush=True)
fell = (heights < 0.15).any(dim=0)
print(f"Envs that fell at any point: {fell.float().mean()*100:.2f}%", flush=True)

env.close()
simulation_app.close()
