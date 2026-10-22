"""Record what the Isaac env feeds the policy next to the raw robot state it was computed from, so the robot-side
observation builder (deploy/desi_runtime/obs.py) can be checked against the training env value by value.

One env, observation noise off, deterministic policy. Per control step: the env's policy obs vector, the policy's action,
joint pos/vel (in the action's joint order), the per-env default joint pos (randomised at startup), base quaternion and
body-frame angular velocity, the velocity command, and the reach/height command state.
Usage: REGISTER_MODULE=bhl_register venv-isaac/bin/python obs_parity_dump.py --task T --checkpoint C --out f.npz
         [--vx 0.4] [--seconds 10]
Then:  venv/bin/python -m deploy.desi_runtime.tests.test_obs_parity f.npz results/policies/desi_<ID>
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
ap.add_argument("--seconds", type=float, default=10.0)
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
cfg.scene.num_envs = 1
cfg.observations.policy.enable_corruption = False
r = cfg.commands.base_velocity.ranges
if r.lin_vel_x != (0.0, 0.0):          # walking tasks: a fixed forward command (touch tasks keep their own)
    r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (0.0, 0.0)
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_standing_envs = 0.0
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
u = env.unwrapped
robot = u.scene["robot"]
jids = u.action_manager.get_term("joint_pos")._joint_ids
jids = list(range(robot.num_joints)) if isinstance(jids, slice) else list(jids)
rec = {k: [] for k in ("obs", "action", "q", "qd", "default_q", "quat_wxyz", "gyro", "vel_cmd", "reach_cmd", "height_cmd",
                                 "box_rel_shoulder", "table_yaw_rel", "lin_vel_b")}
has_box = "box" in u.scene.keys()
if has_box:
    import bhl_register as _br
    import isaaclab.utils.math as math_utils
obs = env.get_observations()
obs = obs[0] if isinstance(obs, tuple) else obs
with torch.inference_mode():
    for t in range(int(args.seconds / u.step_dt)):
        a = policy(obs)
        obs, _, done, _ = env.step(a)
        if bool(done[0]):
            break
        g = lambda x: x[0].detach().cpu().numpy().copy()  # noqa: E731
        o = obs["policy"] if hasattr(obs, "keys") else obs
        rec["obs"].append(g(o)); rec["action"].append(g(a))
        rec["q"].append(g(robot.data.joint_pos[:, jids])); rec["qd"].append(g(robot.data.joint_vel[:, jids]))
        rec["default_q"].append(g(robot.data.default_joint_pos[:, jids]))
        rec["quat_wxyz"].append(g(robot.data.root_quat_w)); rec["gyro"].append(g(robot.data.root_ang_vel_b))
        rec["lin_vel_b"].append(g(robot.data.root_lin_vel_b))
        rec["vel_cmd"].append(g(u.command_manager.get_command("base_velocity")))
        rec["reach_cmd"].append(g(u._desi_r_cmd) if hasattr(u, "_desi_r_cmd") else np.zeros(3, np.float32))
        rec["height_cmd"].append(float(u._desi_h_cmd[0]) if hasattr(u, "_desi_h_cmd") else 0.47)
        if has_box:   # perception inputs of the touch policies: box rel. right shoulder, table yaw rel. robot
            rec["box_rel_shoulder"].append(g(_br._box_rel_shoulder_b(u)))
            yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w)[2]
            rec["table_yaw_rel"].append(float(math_utils.wrap_to_pi(u._desi_table_pose[:, 3] - yaw)[0]))
np.savez(args.out, joint_names=np.array([robot.joint_names[i] for i in jids]), task=args.task,
         **{k: np.array(v) for k, v in rec.items() if v})
print(f"[obs_parity_dump] {len(rec['obs'])} steps -> {args.out}", flush=True)
env.close()
app.close()
