"""Opt-in pose recorder for evaluation scripts (for MuJoCo replay videos of Isaac Sim 5.1 runs).

Enabled only when ROLLOUT_LOG=<path.npz> is set, so scripts behave exactly as before otherwise.
Records the first ROLLOUT_LOG_ENVS envs (default 32) every step: robot root pose + joint angles,
the pose of each named rigid object (e.g. "object", "platform"), and any per-env scalars passed in
(e.g. ee_obj_dist), so the replay can pick an env that actually succeeded.

    from rollout_recorder import RolloutRecorder
    rec = RolloutRecorder(env.unwrapped, objects=("object", "platform"))
    ... each step: rec.step(ee_obj_dist=ee_obj_dist)
    ... at the end: rec.save(genuine_lift=genuine_lift)
"""
import os

import numpy as np


class RolloutRecorder:
    def __init__(self, env, objects=(), robot="robot"):
        self.path = os.environ.get("ROLLOUT_LOG")
        self.enabled = bool(self.path)
        if not self.enabled:
            return
        self.env = env
        self.robot = env.scene[robot]
        self.n = min(int(os.environ.get("ROLLOUT_LOG_ENVS", "32")), env.num_envs)
        self.objects = [o for o in objects if o in env.scene.rigid_objects]
        # box geometry for every named asset (sizes from the scene cfg); static assets (e.g. the
        # AssetBaseCfg pedestal) have no live data, so their fixed pose comes from the cfg too
        self.boxes = {}
        for o in objects:
            c = getattr(env.cfg.scene, o, None)
            size = getattr(getattr(c, "spawn", None), "size", None)
            if c is None or size is None:
                continue
            self.boxes[o] = {"size": list(size), "static": o not in self.objects,
                             "pos": list(c.init_state.pos), "rot": list(c.init_state.rot)}
        self.buf = {"root_pos": [], "root_quat_wxyz": [], "joint_pos": []}
        for o in self.objects:
            self.buf[f"{o}_pos"] = []
            self.buf[f"{o}_quat_wxyz"] = []
        self.extra = {}

    def step(self, **scalars):
        if not self.enabled:
            return
        n, origin = self.n, self.env.scene.env_origins[: self.n]
        self.buf["root_pos"].append((self.robot.data.root_pos_w[:n] - origin).cpu().numpy())
        self.buf["root_quat_wxyz"].append(self.robot.data.root_quat_w[:n].cpu().numpy())
        self.buf["joint_pos"].append(self.robot.data.joint_pos[:n].cpu().numpy())
        for o in self.objects:
            a = self.env.scene[o]
            self.buf[f"{o}_pos"].append((a.data.root_pos_w[:n] - origin).cpu().numpy())
            self.buf[f"{o}_quat_wxyz"].append(a.data.root_quat_w[:n].cpu().numpy())
        for k, v in scalars.items():
            self.extra.setdefault(k, []).append(v[:n].detach().float().cpu().numpy())

    def save(self, **per_env):
        if not self.enabled:
            return
        out = {k: np.stack(v, axis=0) for k, v in self.buf.items()}  # (T, N, ...)
        out.update({k: np.stack(v, axis=0) for k, v in self.extra.items()})
        out.update({k: np.asarray(v[: self.n].detach().cpu().numpy() if hasattr(v, "detach") else v)
                    for k, v in per_env.items()})
        out["joint_names"] = np.array(self.robot.joint_names)
        out["objects"] = np.array(self.objects)
        import json
        out["boxes_json"] = np.array(json.dumps(self.boxes))
        out["step_dt"] = self.env.step_dt
        np.savez(self.path, **out)
        print(f"[rollout_recorder] {out['root_pos'].shape[0]} steps x {self.n} envs -> {self.path}", flush=True)
