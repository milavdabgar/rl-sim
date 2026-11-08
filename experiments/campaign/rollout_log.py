"""Roll out a trained policy in Isaac Sim 5.1 (no camera) and log the robot's pose for replay/video.

Why: Isaac Sim 5.1's renderer segfaults with cameras on this machine and some tasks (Berkeley
Humanoid Lite) don't run on the Isaac Sim 6 stack, so videos are made by logging root pose + joint
angles here and replaying them kinematically in MuJoCo (render_mujoco_replay.py).

Logs env 0 with a fixed velocity command. Output .npz: t, root_pos (T,3), root_quat_wxyz (T,4),
joint_names, joint_pos (T,J), plus foot-contact flags for gait analysis.
Usage: REGISTER_MODULE=bhl_register venv-isaac/bin/python rollout_log.py --task T --checkpoint C \
         --vx 0.4 --seconds 12 --out file.npz
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--vx", type=float, default=0.4)
ap.add_argument("--vy", type=float, default=0.0)
ap.add_argument("--wz", type=float, default=0.0)
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--num_envs", type=int, default=4)
ap.add_argument("--heading-hold", type=float, default=0.0,
                help="H2 (2026-11-08): runtime heading hold, eval only. Gain K: the yaw-rate command becomes "
                     "clip(wz + K * wrap(yaw_start - yaw), +-hold_max). 0 = off (the policy is unchanged)")
ap.add_argument("--hold-max", type=float, default=0.5, help="clip of the heading-hold yaw-rate command, rad/s")
ap.add_argument("overrides", nargs="*", help="key=value env cfg overrides (dotted, e.g. rewards.x.weight=-10)")
AppLauncher.add_app_launcher_args(ap)
args, _ = ap.parse_known_args()
args.headless = True
app = AppLauncher(args).app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
__import__(os.environ.get("REGISTER_MODULE", "bhl_register")).register()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
r = cfg.commands.base_velocity.ranges
r.lin_vel_x = (args.vx, args.vx)
r.lin_vel_y = (args.vy, args.vy)
r.ang_vel_z = (args.wz, args.wz)
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_standing_envs = 0.0
for ov in args.overrides:  # simple dotted-attribute overrides on the env cfg
    k, v = ov.split("=", 1)
    obj = cfg
    parts = k.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], type(getattr(obj, parts[-1]))(eval(v)) if getattr(obj, parts[-1]) is not None else eval(v))
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
robot = env.unwrapped.scene["robot"]
origin = env.unwrapped.scene.env_origins[0]
sensor = env.unwrapped.scene.sensors.get("contact_forces") if hasattr(env.unwrapped.scene, "sensors") else None
foot_ids = None
if sensor is not None:
    # one body per foot: the old "ankle" match took the last two hits, i.e. the right ankle's pitch and roll links,
    # so foot_contact column 0 was never the left foot (found 2026-11-02; gait_metrics.py uses kinematics, unaffected)
    cand = [i for i, n in enumerate(sensor.body_names) if "ankle_roll" in n.lower() or "foot" in n.lower()]
    foot_ids = cand[:2] if len(cand) == 2 else None

steps = int(args.seconds / env.unwrapped.step_dt)
T, P, Q, J, C = [], [], [], [], []
has_box = "box" in env.unwrapped.scene.keys()
BX, TB, BF, TIP, BQ, TQ, TF = [], [], [], [], [], [], []
if has_box:
    import bhl_register as _br
obs = env.get_observations()
obs = obs[0] if isinstance(obs, tuple) else obs
with torch.inference_mode():
    for t in range(steps):
        obs, _, _, _ = env.step(policy(obs))
        if args.heading_hold > 0:   # H2: set the yaw-rate command for the next step from the heading error
            q = robot.data.root_quat_w
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            if t == 0:
                yaw0 = yaw.clone()
            err = torch.atan2(torch.sin(yaw0 - yaw), torch.cos(yaw0 - yaw))
            cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
            cmd_term.vel_command_b[:, 2] = (args.wz + args.heading_hold * err).clamp(-args.hold_max, args.hold_max)
            new_obs = env.unwrapped.observation_manager.compute_group("policy")   # so the policy sees it now
            if hasattr(obs, "keys"):
                obs["policy"] = new_obs
            else:
                obs = new_obs
        T.append(t * env.unwrapped.step_dt)
        P.append((robot.data.root_pos_w[0] - origin).cpu().numpy())
        Q.append(robot.data.root_quat_w[0].cpu().numpy())
        J.append(robot.data.joint_pos[0].cpu().numpy())
        if foot_ids is not None:
            f = sensor.data.net_forces_w[0, foot_ids].norm(dim=-1).cpu().numpy()
            C.append(f > 1.0)
        if has_box:   # touch task: object poses + real hand-box contact force (env 0)
            BX.append((env.unwrapped.scene["box"].data.root_pos_w[0] - origin).cpu().numpy())
            TB.append((env.unwrapped.scene["table"].data.root_pos_w[0] - origin).cpu().numpy())
            BF.append(float(_br.box_hand_force(env.unwrapped)[0]))
            if "table_contact" in env.unwrapped.scene.keys():
                TF.append(float(env.unwrapped.scene["table_contact"].data.force_matrix_w[0].norm(dim=-1).sum()))
            BQ.append(env.unwrapped.scene["box"].data.root_quat_w[0].cpu().numpy())
            TQ.append(env.unwrapped.scene["table"].data.root_quat_w[0].cpu().numpy())
            TIP.append((_br._hand_tip_w(env.unwrapped)[0] - origin).cpu().numpy())
np.savez(args.out, t=np.array(T), root_pos=np.array(P), root_quat_wxyz=np.array(Q),
         joint_names=np.array(robot.joint_names), joint_pos=np.array(J),
         foot_contact=np.array(C) if C else np.zeros((0, 2), bool), step_dt=env.unwrapped.step_dt,
         **({"box_pos": np.array(BX), "table_pos": np.array(TB), "box_hand_force": np.array(BF),
             "hand_tip": np.array(TIP), "box_quat_wxyz": np.array(BQ), "table_quat_wxyz": np.array(TQ),
             **({"table_robot_force": np.array(TF)} if TF else {})} if has_box else {}))
print(f"[rollout_log] {len(T)} steps -> {args.out}", flush=True)
env.close()
app.close()
