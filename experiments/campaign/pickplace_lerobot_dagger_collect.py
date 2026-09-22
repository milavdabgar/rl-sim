"""DAgger-style corrective demo collection for LeRobot pick-and-place, round N.

Motivation (2026-09-22): the first ACT attempt (pickplace_lerobot_act_collect_demos.py
+ eval_act_lerobot_pickplace.py) failed with a classic behavior-cloning covariate-shift
signature -- ee-object distance grew monotonically from rollout start regardless of
demo volume (98 -> 598 demos made no difference), always ending in a NaN blowup within
a few hundred steps. Diagnosis: LeRobot's reach-only task has no scripted attach/lock
step to convert a momentary success into a permanent one (unlike AiNex's grasp), so
small per-step arm-tracking error compounds indefinitely once the state drifts off the
training distribution, and offline demos from the scripted controller ALONE never
cover those drifted states.

This script implements the standard DAgger fix, adapted to this task's own oracle: the
scripted IK controller is deterministic given the live ee/object state, so it can label
ANY visited state, not just the states its own scripted trajectory would visit.

Procedure:
  1. The CURRENT ACT policy (hybrid mode, rate-limited) actually DRIVES the rollout --
     this visits the real on-policy state distribution, including the drifted states a
     purely-offline scripted-demo dataset never contains.
  2. At every step, the oracle IK controller ALSO computes what it would do from that
     SAME live state -- this is the corrective label DAgger aggregates, independent of
     what the ACT policy actually did.
  3. Recorded demo action = the oracle's FULL 20-dim action (frozen-policy legs at that
     state + oracle arm), not the ACT policy's own (possibly-drifting) action.
  4. LeRobotPickPlaceEnvCfg sets episode_length_s=4.0 (200 steps @ dt=0.02) -- MUCH
     shorter than AiNex's inherited 20s/1000-step default, so a multi-hundred-step
     rollout here hits several natural episode resets. Demos are segmented per-episode
     (save-on-done, matching pickplace_lerobot_act_collect_demos.py's own pattern) so a
     saved trajectory never spans a reset boundary. The ACT policy's own history_buffer
     is also explicitly cleared on reset (a real bug found and fixed in
     eval_act_lerobot_pickplace.py the same day: leaving it uncleared feeds the policy
     a context window mixing stale pre-reset observations with fresh post-reset ones,
     which alone was corrupting rollouts independent of any genuine distributional-shift
     issue -- fixing it there reduced but did not eliminate the divergence).
  5. No genuine-lift/sustained-frac style filtering: unlike the v1/v2 scripted-only
     demos, the value here is broad coverage of "what to do once things start
     drifting," not just examples of already-good trajectories -- every completed
     episode segment is saved, and a per-step finiteness check drops only the rare
     corrupted state rather than the whole trajectory.
"""
import argparse
import os
import sys
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-LeRobotHumanoid-PickPlace-v0")
parser.add_argument("--locomotion_checkpoint", type=str, required=True)
parser.add_argument("--act_policy", type=str, required=True,
                     help="The CURRENT ACT policy driving the rollout (visits its own on-policy states).")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=1000,
                     help="Total rollout steps. Episodes reset every 200 steps "
                          "(episode_length_s=4.0), so this yields ~5 episode-segments "
                          "per env, each saved as its own demo.")
parser.add_argument("--reach_threshold", type=float, default=0.08)
parser.add_argument("--ik_lambda", type=float, default=0.2)
parser.add_argument("--max_arm_dq", type=float, default=0.16,
                     help="Rate-limit on the ACT policy's own arm action (action-units/step), "
                          "matching eval_act_lerobot_pickplace.py's mitigation -- keeps the "
                          "DRIVING policy consistent with how it will actually be deployed/evaluated.")
parser.add_argument("--action_noise_std", type=float, default=0.0,
                     help="Gaussian noise std (action-units) added to the driving policy's arm "
                          "action before rate-limiting. 2026-09-22 round 1->round 2 finding: "
                          "round 2's driving policy (round 1's own retrained checkpoint) was too "
                          "similar to round 1's to visit meaningfully new states, so its "
                          "corrective demos mostly duplicated round 1's own coverage instead of "
                          "adding new information -- diluting the clean-demo:correction ratio for "
                          "no gain. Injecting noise forces the SAME driving policy to visit a "
                          "wider region than its own near-deterministic behavior reaches, without "
                          "needing a meaningfully different (retrained) policy to do so.")
parser.add_argument("--out_dir", type=str, default="demos/pickplace_lerobot_dagger_r1")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REGISTER_MODULE = os.environ.get("REGISTER_MODULE", "lerobot_humanoid_register")
_reg = __import__(REGISTER_MODULE)
_reg.register()

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from train_act_pickplace import ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(args_cli.act_policy, weights_only=False)
act_policy = ACTPolicy(ckpt["obs_dim"], ckpt["history_len"], ckpt["chunk_size"], ckpt["action_dim"],
                        hidden_dims=ckpt.get("hidden_dims")).to(device)
act_policy.load_state_dict(ckpt["model_state_dict"])
act_policy.eval()
history_len = ckpt["history_len"]
chunk_size = ckpt["chunk_size"]
print(f"[DAGGER] Driving rollout with ACT policy from {args_cli.act_policy} "
      f"(val_loss={ckpt['val_loss']:.6f})", flush=True)

env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")

env = gym.make(args_cli.task, cfg=env_cfg)
wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

runner = OnPolicyRunner(wrapped_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args_cli.locomotion_checkpoint)
locomotion_policy = runner.get_inference_policy(device=device)
print(f"[DAGGER] Loaded frozen locomotion policy: {args_cli.locomotion_checkpoint}", flush=True)

robot = env.unwrapped.scene["robot"]
obj = env.unwrapped.scene["object"]

all_joint_ids, all_joint_names = robot.find_joints([".*"])
arm_joint_ids, arm_joint_names = robot.find_joints(
    ["shoulder1_right", "shoulder2_right", "shoulder3_right", "elbow_right"]
)
arm_action_idx = [all_joint_ids.index(j) for j in arm_joint_ids]
ee_body_ids, ee_body_names = robot.find_bodies(["forarm_subassembly"])
ee_body_idx = ee_body_ids[0]
print(f"[DAGGER] arm_joint_ids: {arm_joint_ids}  ee_body_idx: {ee_body_idx}", flush=True)

ik_cfg = DifferentialIKControllerCfg(command_type="position", use_relative_mode=False, ik_method="dls",
                                      ik_params={"lambda_val": args_cli.ik_lambda})
ik_controller = DifferentialIKController(cfg=ik_cfg, num_envs=args_cli.num_envs, device=device)

jacobi_arm_joint_ids = [i + 6 for i in arm_joint_ids]
ACTION_SCALE = 0.5
IK_MAX_ARM_DQ = 0.08  # matches the scripted collector's own oracle rate limit

default_joint_pos = robot.data.default_joint_pos.clone()

def mask_arm_from_obs(obs_tensor):
    masked = obs_tensor.clone()
    for idx in arm_action_idx:
        masked[:, 12 + idx] = 0.0
        masked[:, 32 + idx] = 0.0
        masked[:, 52 + idx] = 0.0
    return masked

def masked_obs_dict(obs_td, obs_plain_tensor):
    masked_dict = obs_td.clone() if hasattr(obs_td, "clone") else obs_td.copy()
    masked_dict["policy"] = mask_arm_from_obs(obs_plain_tensor)
    return masked_dict

os.makedirs(args_cli.out_dir, exist_ok=True)
demo_buffers = [[] for _ in range(args_cli.num_envs)]
saved_demo_count = 0

obs = wrapped_env.get_observations()
obs_plain = obs["policy"] if hasattr(obs, "keys") else obs
history_buffer = obs_plain.unsqueeze(1).repeat(1, history_len, 1).to(device)
ensemble_buffer = torch.zeros(args_cli.num_envs, chunk_size, ckpt["action_dim"], device=device)
ensemble_counts = torch.zeros(args_cli.num_envs, chunk_size, 1, device=device)
prev_arm_action = torch.zeros(args_cli.num_envs, len(arm_action_idx), device=device)

print(f"[DAGGER] Rolling out {args_cli.steps} steps across {args_cli.num_envs} envs "
      f"(ACT drives, oracle labels), episodes reset every 200 steps, saving to "
      f"{args_cli.out_dir}...", flush=True)
with torch.inference_mode():
    for i in range(args_cli.steps):
        # --- ACT policy predicts the DRIVING action (matches eval's rate-limited hybrid mode) ---
        flat_hist = history_buffer.view(args_cli.num_envs, -1)
        pred_chunk = act_policy(flat_hist)
        ensemble_buffer += pred_chunk
        ensemble_counts += 1.0
        curr_action = ensemble_buffer[:, 0, :] / ensemble_counts[:, 0, :]
        ensemble_buffer = torch.roll(ensemble_buffer, shifts=-1, dims=1)
        ensemble_counts = torch.roll(ensemble_counts, shifts=-1, dims=1)
        ensemble_buffer[:, -1, :] = 0.0
        ensemble_counts[:, -1, :] = 0.0

        driving_actions = locomotion_policy(masked_obs_dict(obs, obs_plain))
        noisy_arm_action = curr_action[:, arm_action_idx]
        if args_cli.action_noise_std > 0.0:
            noisy_arm_action = noisy_arm_action + torch.randn_like(noisy_arm_action) * args_cli.action_noise_std
        driving_actions[:, arm_action_idx] = noisy_arm_action
        arm_delta = torch.clamp(driving_actions[:, arm_action_idx] - prev_arm_action,
                                 min=-args_cli.max_arm_dq, max=args_cli.max_arm_dq)
        driving_actions[:, arm_action_idx] = prev_arm_action + arm_delta
        prev_arm_action = driving_actions[:, arm_action_idx].clone()

        # --- Oracle computes the CORRECTIVE label from the SAME live state ---
        ee_pos = robot.data.body_pos_w[:, ee_body_idx]
        ee_quat = robot.data.body_quat_w[:, ee_body_idx]
        obj_pos = obj.data.root_pos_w.clone()

        jacobian_full = robot.root_physx_view.get_jacobians()
        jacobian_pos = jacobian_full[:, ee_body_idx, 0:3, :][:, :, jacobi_arm_joint_ids]
        arm_joint_pos_curr = robot.data.joint_pos[:, arm_joint_ids]
        ik_controller.set_command(obj_pos, ee_pos=ee_pos, ee_quat=ee_quat)
        arm_joint_pos_des_raw = ik_controller.compute(ee_pos, ee_quat, jacobian_pos, arm_joint_pos_curr)
        arm_ik_delta = torch.clamp(arm_joint_pos_des_raw - arm_joint_pos_curr,
                                    min=-IK_MAX_ARM_DQ, max=IK_MAX_ARM_DQ)
        arm_joint_pos_des = arm_joint_pos_curr + arm_ik_delta

        oracle_actions = driving_actions.clone()
        oracle_arm_action = (arm_joint_pos_des - default_joint_pos[:, arm_joint_ids]) / ACTION_SCALE
        oracle_actions[:, arm_action_idx] = oracle_arm_action

        # Record (visited obs, ORACLE action) -- the DAgger aggregation pair. A per-step
        # finiteness check drops only a corrupted individual step, not the whole episode.
        valid = torch.isfinite(obs_plain).all(dim=1) & torch.isfinite(oracle_actions).all(dim=1)
        obs_policy_cpu = obs_plain.cpu()
        action_cpu = oracle_actions.cpu()
        for e in range(args_cli.num_envs):
            if valid[e]:
                demo_buffers[e].append((obs_policy_cpu[e].clone(), action_cpu[e].clone()))

        # --- Step the sim with the ACT-driven action (visits the real on-policy distribution) ---
        obs, _, dones, _ = wrapped_env.step(driving_actions)
        obs_plain = obs["policy"] if hasattr(obs, "keys") else obs

        done_ids = dones.nonzero(as_tuple=True)[0]
        if len(done_ids) > 0:
            ensemble_buffer[done_ids] = 0.0
            ensemble_counts[done_ids] = 0.0
            # Same history_buffer / rate-limit reset fix as eval_act_lerobot_pickplace.py
            # (see module docstring point 4) -- without it, the ACT policy driving this
            # rollout would itself see corrupted post-reset context.
            history_buffer[done_ids] = obs_plain[done_ids].unsqueeze(1).repeat(1, history_len, 1)
            prev_arm_action[done_ids] = 0.0
            # Finalize and save each just-completed episode's segment, then start fresh.
            for e in done_ids.tolist():
                if len(demo_buffers[e]) > 0:
                    obs_traj = torch.stack([o for o, a in demo_buffers[e]])
                    action_traj = torch.stack([a for o, a in demo_buffers[e]])
                    torch.save(
                        {"obs": obs_traj, "actions": action_traj},
                        os.path.join(args_cli.out_dir, f"demo_{saved_demo_count:05d}.pt"),
                    )
                    saved_demo_count += 1
                demo_buffers[e] = []

        if i % 50 == 0:
            print(f"[DAGGER] step {i}  demos_saved={saved_demo_count}  "
                  f"mean_ee_obj_dist={torch.norm(obj_pos - ee_pos, dim=1).mean():.4f}", flush=True)

print(f"\n[DAGGER] Saving trailing in-progress episode segments...", flush=True)
for e in range(args_cli.num_envs):
    if len(demo_buffers[e]) == 0:
        continue
    obs_traj = torch.stack([o for o, a in demo_buffers[e]])
    action_traj = torch.stack([a for o, a in demo_buffers[e]])
    torch.save(
        {"obs": obs_traj, "actions": action_traj},
        os.path.join(args_cli.out_dir, f"demo_{saved_demo_count:05d}.pt"),
    )
    saved_demo_count += 1

print(f"[DAGGER] Done. Saved {saved_demo_count} corrective trajectories to {args_cli.out_dir}", flush=True)

env.close()
simulation_app.close()
