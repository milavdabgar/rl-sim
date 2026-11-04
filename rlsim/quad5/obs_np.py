"""numpy observation builder shared by the MuJoCo sim2sim check and the robot runtime (deploy/quad5_runtime).

Must match Quad5Env._observe term for term; tests/test_quad5_obs.py checks it against the torch env.
"""
import math

import numpy as np

from .params import INT_CLAMP, INT_LEAK

POLICY_DT = 0.02


def quat_to_R(q):
    """wxyz unit quaternion -> body-to-world rotation matrix."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class ObsBuilder:
    def __init__(self, max_rate, integral=False, leak=INT_LEAK, clamp=INT_CLAMP):
        self.max_rate = np.asarray(max_rate, np.float64)
        self.integral, self.leak, self.clamp = integral, leak, clamp
        self.err_int = np.zeros(3)
        self.last_action = np.zeros(4)
        self.fresh = True

    def goal_frame(self, v, goal_yaw):
        c, s = math.cos(goal_yaw), math.sin(goal_yaw)
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])

    def build(self, pos, vel, quat_wxyz, rate_body, goal, goal_yaw, goal_vel=None):
        """Observation from the newest state. The env integrates the error with the post-step position just
        before observing, except for the first observation after a reset, and so does this. goal_vel: the moving
        goal's velocity (world frame); the policy sees its velocity relative to it, as env.goal_vel."""
        if self.integral and not self.fresh:
            e = self.goal_frame(np.asarray(pos) - goal, goal_yaw)
            self.err_int = np.clip(self.err_int * self.leak + POLICY_DT * e, -self.clamp, self.clamp)
        self.fresh = False
        R = quat_to_R(quat_wxyz)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        ye = math.atan2(R[1, 0], R[0, 0]) - goal_yaw
        o = [self.goal_frame(np.asarray(pos) - goal, goal_yaw), self.goal_frame(np.asarray(vel) - (0 if goal_vel is None else goal_vel), goal_yaw), grav,
             [math.sin(ye), math.cos(ye)], np.asarray(rate_body) / self.max_rate, self.last_action]
        if self.integral:
            o.append(self.err_int)
        return np.concatenate(o).astype(np.float32)

    def set_action(self, action):
        """Call once per policy step with the action that was sent; the next observation carries it."""
        self.last_action = np.clip(np.asarray(action, np.float64), -1, 1)

    def reset(self):
        self.err_int[:] = 0
        self.last_action[:] = 0
        self.fresh = True
