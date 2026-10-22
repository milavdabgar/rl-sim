"""Policy deployment spec: the .onnx exported by experiments/campaign/export_onnx.py plus its .json "deploy" block.

Nothing about the observation layout, joint order, default pose, action scale or PD gains is hard-coded on the robot;
it all comes from the training run's params/env.yaml via the exporter, so a policy and its spec always travel together.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PolicySpec:
    run: str
    onnx_path: Path
    obs_dim: int
    action_dim: int
    control_hz: float
    joint_names: list
    default_joint_pos: np.ndarray
    action_scale: float
    joint_kp: np.ndarray
    joint_kd: np.ndarray
    effort_limit: np.ndarray
    armature: np.ndarray
    physics_dt: float
    decimation: int
    obs_terms: list          # [{"name", "func"}] in policy-input order
    command_ranges: dict     # lin_vel_x / lin_vel_y / ang_vel_z: [lo, hi] seen in training
    constants: dict
    train_max_delay_substeps: int

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def term_funcs(self) -> list:
        return [t["func"] for t in self.obs_terms]


def load_spec(path) -> PolicySpec:
    """path: results/policies/desi_<ID> with or without the .onnx/.json suffix."""
    p = Path(path)
    stem = p.with_suffix("") if p.suffix in (".onnx", ".json") else p
    meta = json.loads(stem.with_suffix(".json").read_text())
    if "deploy" not in meta:
        raise ValueError(f"{stem}.json has no deploy spec: re-export it with experiments/campaign/export_onnx.py")
    d = meta["deploy"]
    arr = lambda k: np.asarray(d[k], dtype=np.float32)  # noqa: E731
    spec = PolicySpec(
        run=meta["run"], onnx_path=stem.with_suffix(".onnx"), obs_dim=meta["obs_dim"], action_dim=meta["action_dim"],
        control_hz=float(meta["control_hz"]), joint_names=list(d["joint_names"]),
        default_joint_pos=arr("default_joint_pos"), action_scale=float(d["action_scale"]),
        joint_kp=arr("joint_kp"), joint_kd=arr("joint_kd"), effort_limit=arr("effort_limit"), armature=arr("armature"),
        physics_dt=float(d["physics_dt"]), decimation=int(d["decimation"]), obs_terms=list(d["obs_terms"]),
        command_ranges=d["command_ranges"], constants=d["constants"],
        train_max_delay_substeps=int(d.get("train_max_delay_substeps") or 0))
    n = len(spec.joint_names)
    assert spec.action_dim == n and all(len(a) == n for a in (spec.default_joint_pos, spec.joint_kp, spec.joint_kd,
                                                               spec.effort_limit)), "inconsistent joint arrays"
    assert abs(spec.physics_dt * spec.decimation - spec.control_dt) < 1e-9, "control rate does not match the env"
    return spec
