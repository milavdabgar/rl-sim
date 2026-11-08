"""Deterministic fall rate over many envs (2026-10-17): training's Episode_Termination numbers include PPO's action
noise, so they overstate falls of the deployed (mean-action) policy. This runs N envs with the task's own command /
target distribution for --seconds and reports falls per finished episode, plus touch metrics on touch tasks.
Usage: REGISTER_MODULE=bhl_register venv-isaac/bin/python eval_falls.py --task T --checkpoint C [--num_envs 512]
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--num_envs", type=int, default=512)
ap.add_argument("--heading-hold", type=float, default=-1.0,
                help="H2 (2026-11-08): -1 = off (training command distribution). >= 0: turn commands set to 0 and the "
                     "yaw-rate command = clip(K * wrap(yaw_ref - yaw), +-hold_max), yaw_ref = heading at episode start. "
                     "K = 0 is the matching baseline (no turn commands, no hold)")
ap.add_argument("--hold-max", type=float, default=0.5)
ap.add_argument("overrides", nargs="*", help="key=value env cfg overrides (dotted)")
AppLauncher.add_app_launcher_args(ap)
args, _ = ap.parse_known_args()
args.headless = True
app = AppLauncher(args).app

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
__import__(os.environ.get("REGISTER_MODULE", "bhl_register")).register()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.num_envs
for ov in args.overrides:
    k, v = ov.split("=", 1)
    obj = cfg
    parts = k.split(".")
    for p in parts[:-1]:
        obj = obj[p] if isinstance(obj, dict) else getattr(obj, p)
    old = obj.get(parts[-1]) if isinstance(obj, dict) else getattr(obj, parts[-1])
    new = type(old)(eval(v)) if old is not None else eval(v)
    if isinstance(obj, dict):
        obj[parts[-1]] = new
    else:
        setattr(obj, parts[-1], new)
H2 = args.heading_hold >= 0
if H2:
    cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.base_velocity.heading_command = False
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
u = env.unwrapped
has_box = "box" in u.scene.keys()
if has_box:
    import bhl_register as br
falls = timeouts = 0
contact = off = n = 0.0
obs = env.get_observations()
obs = obs[0] if isinstance(obs, tuple) else obs
def _yaw(q):
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
robot = u.scene["robot"]
yaw_ref = _yaw(robot.data.root_quat_w).clone()
err_sum = err_n = 0.0
with torch.inference_mode():
    for _ in range(int(args.seconds / u.step_dt)):
        obs, _, dones, extras = env.step(policy(obs))
        if H2:
            yaw = _yaw(robot.data.root_quat_w)
            yaw_ref = torch.where(dones.bool(), yaw, yaw_ref)          # new episode: hold its start heading
            err = torch.atan2(torch.sin(yaw_ref - yaw), torch.cos(yaw_ref - yaw))
            err_sum += float(err.abs().mean()); err_n += 1
            u.command_manager.get_term("base_velocity").vel_command_b[:, 2] = \
                (args.heading_hold * err).clamp(-args.hold_max, args.hold_max)
            new_obs = u.observation_manager.compute_group("policy")
            if hasattr(obs, "keys"):
                obs["policy"] = new_obs
            else:
                obs = new_obs
        to = extras.get("time_outs", torch.zeros_like(dones)).bool()
        d = dones.bool()
        falls += int((d & ~to).sum())
        timeouts += int((d & to).sum())
        if has_box:
            contact += float(br.touch_contact(u).mean())
            off += float(br.box_off_table(u).mean())
            n += 1
msg = f"eval_falls {args.task} hold={args.heading_hold} episodes={falls + timeouts} falls={falls} fall_rate={falls / max(falls + timeouts, 1):.3f}"
if H2:
    msg += f" mean_abs_heading_err_deg={57.2958 * err_sum / max(err_n, 1):.1f}"
if has_box:
    msg += f" contact_frac={contact / n:.3f} box_off_table_frac={off / n:.3f}"
print(msg, flush=True)
os._exit(0)   # app.close() hangs on this machine after a headless run (seen 2026-10-17: 25 min to timeout)
