"""Rebuild the training observation vector from robot sensors, term by term, exactly as the Isaac Lab env computes it.

Each obs term in the spec names the env function that produced it during training; every function the policies use has
an encoder here. An unknown function is a hard error: guessing a layout would feed the network garbage.

  generated_commands   (3) commanded vx, vy [m/s], wz [rad/s] in the base frame
  obs_goto_command     (3) TouchWalk: the same slot, computed from the box pose (goto_command below)
  base_ang_vel         (3) gyro in the base frame [rad/s]
  projected_gravity    (3) unit gravity vector in the base frame (from the IMU orientation)
  joint_pos_rel       (22) q - default_joint_pos
  joint_vel_rel       (22) qd
  last_action         (22) previous raw policy output
  obs_reach_command    (3) right-hand target rel. right shoulder, base frame [m] x 5
  obs_box_rel          (3) box centre rel. right shoulder, base frame [m] x 5 (from perception)
  obs_height_command   (1) (target hip height [m] - 0.40) x 5
"""
from dataclasses import dataclass, field

import numpy as np

from .spec import PolicySpec

TERM_DIMS = {"generated_commands": 3, "obs_goto_command": 3, "base_ang_vel": 3, "projected_gravity": 3,
             "joint_pos_rel": None, "joint_vel_rel": None, "last_action": None,
             "obs_reach_command": 3, "obs_box_rel": 3, "obs_height_command": 1}


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v from the world into the body frame of orientation q (w, x, y, z), as isaaclab quat_apply_inverse."""
    w, xyz = q_wxyz[0], q_wxyz[1:4]
    return v * (2.0 * w * w - 1.0) - np.cross(xyz, v) * w * 2.0 + xyz * np.dot(xyz, v) * 2.0


def yaw_of(q_wxyz: np.ndarray) -> float:
    """Heading [rad] of orientation q (w, x, y, z) about world z, as rollout_log.py's heading hold computes it."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    return quat_rotate_inverse(np.asarray(q_wxyz, dtype=np.float64), np.array([0.0, 0.0, -1.0])).astype(np.float32)


@dataclass
class RobotState:
    q: np.ndarray            # joint positions [rad], spec.joint_names order
    qd: np.ndarray           # joint velocities [rad/s]
    quat_wxyz: np.ndarray    # base orientation (IMU, yaw only used by the optional heading hold)
    gyro: np.ndarray         # base angular velocity in the base frame [rad/s]
    t: float = 0.0


@dataclass
class TaskInputs:
    """Everything the policy observes that is not proprioception. Units as in the training env (see module doc)."""
    vel_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    hip_height: float = 0.47                 # obs_height_command target [m]; 0.47 = standing
    reach_target: np.ndarray = None          # obs_reach_command target rel. right shoulder [m]
    box_rel_shoulder: np.ndarray = None      # obs_box_rel / goto input from perception [m]
    table_yaw_rel: float = 0.0               # table yaw minus robot yaw [rad], for the goto command


def goto_command(spec: PolicySpec, box_rel_shoulder: np.ndarray, table_yaw_rel: float) -> np.ndarray:
    """bhl_register.obs_goto_command in numpy: walk until the box is in the centre of the reach region, face the table."""
    c = spec.constants["touch"]
    ex = box_rel_shoulder[0] - (c["t_lo"][0] + c["t_hi"][0]) / 2
    ey = box_rel_shoulder[1] - (c["t_lo"][1] + c["t_hi"][1]) / 2
    far = np.hypot(ex, ey) > c["goto_deadband"]
    g = c["goto_gain"]
    eyaw = (table_yaw_rel + np.pi) % (2 * np.pi) - np.pi
    return np.array([np.clip(g * ex, -0.3, 0.6) if far else 0.0,
                     np.clip(g * ey, -0.2, 0.2) if far else 0.0,
                     np.clip(eyaw, -0.5, 0.5) if abs(eyaw) > 0.05 else 0.0], dtype=np.float32)


class ObsBuilder:
    def __init__(self, spec: PolicySpec):
        self.spec = spec
        n = len(spec.joint_names)
        unknown = [f for f in spec.term_funcs if f not in TERM_DIMS]
        if unknown:
            raise ValueError(f"{spec.run}: no encoder for obs terms {unknown}; add one before deploying this policy")
        dims = [TERM_DIMS[f] or n for f in spec.term_funcs]
        if sum(dims) != spec.obs_dim:
            raise ValueError(f"{spec.run}: obs terms add up to {sum(dims)}, the network takes {spec.obs_dim}")
        self.slices, i = {}, 0
        for f, d in zip(spec.term_funcs, dims):
            self.slices[f] = slice(i, i + d)
            i += d

    def build(self, s: RobotState, task: TaskInputs, last_action: np.ndarray) -> np.ndarray:
        sp, k = self.spec, self.spec.constants
        parts = []
        for f in sp.term_funcs:
            if f == "generated_commands":
                v = task.vel_cmd
            elif f == "obs_goto_command":
                v = goto_command(sp, _need(task.box_rel_shoulder, f), task.table_yaw_rel)
            elif f == "base_ang_vel":
                v = s.gyro
            elif f == "projected_gravity":
                v = projected_gravity(s.quat_wxyz)
            elif f == "joint_pos_rel":
                v = s.q - sp.default_joint_pos
            elif f == "joint_vel_rel":
                v = s.qd
            elif f == "last_action":
                v = last_action
            elif f == "obs_reach_command":
                v = _need(task.reach_target, f) * k["reach_cmd"]["gain"]
            elif f == "obs_box_rel":
                v = _need(task.box_rel_shoulder, f) * k["reach_cmd"]["gain"]
            elif f == "obs_height_command":
                h = k["height_cmd"]
                v = [(np.clip(task.hip_height, h["min"], h["max"]) - h["center"]) * h["gain"]]
            parts.append(np.asarray(v, dtype=np.float32).ravel())
        return np.concatenate(parts)


def _need(v, term):
    if v is None:
        raise ValueError(f"policy observes {term} but no value was given in TaskInputs")
    return np.asarray(v, dtype=np.float32)
