"""Sim-to-sim check: run an exported policy through the full runtime (spec -> obs builder -> ONNX -> safety -> PD) in
MuJoCo and report falls and command tracking. A policy that works in Isaac but falls here points at a runtime bug (obs
layout, scaling, joint order, gains) or at a sim-to-sim gap; both must be understood before the real robot.

  venv/bin/python -m deploy.desi_runtime.sim2sim results/policies/desi_C329 --vx 0.4 --seconds 20 [--episodes 10]
      [--push 0.5] [--latency-ms 20] [--effort-scale 0.8] [--height 0.40] [--reach 0.2 -0.1 -0.1] [--npz out.npz]
"""
import argparse

import numpy as np

from .backends.mujoco_backend import MujocoBackend
from .controller import Controller, Mode, SafetyCfg
from .spec import load_spec


def episode(spec, a, seed):
    rng = np.random.default_rng(seed)
    be = MujocoBackend(spec, latency_s=a.latency_ms / 1000, effort_scale=a.effort_scale, seed=seed)
    ctl = Controller(spec, be, SafetyCfg(heading_hold_k=a.heading_hold))
    ctl.task.hip_height = a.height
    ctl.task.reach_target = np.array(a.reach, np.float32)
    be.gantry = True                       # as on the robot: ramp to the default pose hanging from the stand
    ctl.request(Mode.STAND)
    ctl.run(ctl.safety.stand_ramp_s + 0.5)
    be.gantry = False
    ctl.request(Mode.POLICY)
    ctl.set_command(a.vx, a.vy, a.wz)
    log = {"t": [], "pos": [], "quat": [], "v_b": [], "q": [], "action": [], "mode": []}
    next_push = rng.uniform(4, 8)
    fell_at = None
    z0 = be.base_pos()[2]                  # this MJCF's base origin sits at foot level, so judge falls by the drop

    def on_tick(k, info, c):
        nonlocal next_push, fell_at
        t = (k + 1) * spec.control_dt
        if a.push and t >= next_push:
            be.push(*rng.uniform(-a.push, a.push, 2))
            next_push = t + rng.uniform(8, 12)
        if fell_at is None and (c.fault or be.base_pos()[2] < z0 - 0.25):
            fell_at = t
        log["t"].append(t); log["pos"].append(be.base_pos()); log["quat"].append(be.d.qpos[3:7].copy())
        log["v_b"].append(be.base_lin_vel_b())
        log["q"].append(be.read().q); log["action"].append(c.last_action.copy()); log["mode"].append(c.mode.value)

    ctl.run(a.seconds, on_tick=on_tick)
    v = np.array(log["v_b"])
    settle = int(2.0 / spec.control_dt)            # skip the command ramp-up when scoring tracking
    end = len(v) if fell_at is None else int(fell_at / spec.control_dt)
    vx = float(v[settle:end, 0].mean()) if end > settle else float("nan")
    vy = float(v[settle:end, 1].mean()) if end > settle else float("nan")
    from .obs import yaw_of
    yaws = np.unwrap([yaw_of(q) for q in log["quat"][settle:end]]) if end > settle else [np.nan]
    log["yaw_drift_deg"] = float(np.degrees(yaws[-1] - yaws[0]))
    return fell_at, vx, vy, ctl.fault, {k: np.array(x) for k, x in log.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--vx", type=float, default=0.4)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--push", type=float, default=0.0, help="push velocity range [m/s], every 8-12 s")
    ap.add_argument("--latency-ms", type=float, default=0.0)
    ap.add_argument("--effort-scale", type=float, default=1.0)
    ap.add_argument("--height", type=float, default=0.47, help="hip height command for crouch policies [m]")
    ap.add_argument("--reach", type=float, nargs=3, default=(0.15, -0.12, -0.15), help="reach target rel. shoulder")
    ap.add_argument("--heading-hold", type=float, default=0.0, help="H2 heading-hold gain K (evals use 1.0); 0 = off")
    ap.add_argument("--npz", help="save the first episode's log")
    a = ap.parse_args()
    spec = load_spec(a.policy)
    falls = []
    for ep in range(a.episodes):
        fell_at, vx, vy, fault, log = episode(spec, a, seed=ep)
        falls.append(fell_at is not None)
        print(f"{spec.run} ep{ep}: {'FELL at %.1fs' % fell_at if fell_at else 'upright'}  vx={vx:.3f} vy={vy:.3f} "
              f"(cmd {a.vx:.2f}, {a.vy:.2f})  yaw drift {log['yaw_drift_deg']:+.0f} deg" + (f"  fault: {fault}" if fault else ""), flush=True)
        if ep == 0 and a.npz:
            # also in rollout_log.py's format, so experiments/campaign/render_mujoco_replay.py can render it
            np.savez(a.npz, joint_names=spec.joint_names, root_pos=log["pos"], root_quat_wxyz=log["quat"],
                     joint_pos=log["q"], step_dt=spec.control_dt, **log)
    print(f"{spec.run}: fell {sum(falls)}/{len(falls)}  latency {a.latency_ms:.0f} ms  effort x{a.effort_scale}  "
          f"push {a.push}  heading hold K={a.heading_hold}")


if __name__ == "__main__":
    main()
