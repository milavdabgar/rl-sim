"""Physics domain randomization for the SO-101 pick-and-place sim (sim-to-real, next to so101_visual_dr).

Visual DR prepares the policy for a different camera picture; a real arm also fails on things the picture does not
show: a cube a bit bigger / heavier / more slippery than in sim, servos that are softer or stiffer than the model, a
weaker gripper and the USB + servo-bus delay between the leader / policy target and the follower moving.
Per episode (`episode(seed)`, after env.reset):
  target cube: half-size x0.88-1.12 (2.2-2.8 cm cube), mass x0.5-2 (15-60 g), sliding friction x0.6-1.3
  every joint servo: position gain kp x0.8-1.2, damping x0.7-1.3 (independent per joint)
  gripper: force limit x0.6-1.0
  control delay: 0-6 control steps of 10 ms (0-60 ms), applied with `act(a)` in place of the raw action
SO101_PDR_SCALE (default 1) widens the ranges about nominal, like SO101_VDR_SCALE.
Used by rlsim.so101_record_sim_dataset --physics-dr and rlsim.so101_act_rollout --physics-dr.
"""
import collections
import os

import mujoco
import numpy as np

TARGET_GEOM = 2                     # red cube (single box geom: collision + visual)
GRIPPER_ACT = 5
SCALE = float(os.environ.get("SO101_PDR_SCALE", "1"))

CUBE_SIZE = (0.88, 1.12)
CUBE_MASS = (0.5, 2.0)              # log-uniform
CUBE_FRICTION = (0.6, 1.3)
KP = (0.8, 1.2)
DAMPING = (0.7, 1.3)
GRIP_FORCE = (0.6, 1.0)
DELAY_STEPS = (0, 6)                # inclusive, 10 ms each


def _w(lo, hi, s=SCALE, centre=1.0):
    return centre - (centre - lo) * s, centre + (hi - centre) * s


class PhysicsDR:
    def __init__(self, model):
        self.m = model
        self.body = model.geom_bodyid[TARGET_GEOM]
        self.nom = {k: getattr(model, k).copy() for k in
                    ("geom_size", "geom_rbound", "geom_aabb", "geom_friction", "body_mass", "body_inertia",
                     "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")}
        self.delay, self.buf = 0, collections.deque()

    def restore(self):
        for k, v in self.nom.items():
            getattr(self.m, k)[:] = v

    def episode(self, seed):
        self.restore()
        r = np.random.default_rng(seed + 104_729)
        m, u, g, b = self.m, r.uniform, TARGET_GEOM, self.body
        s = u(*np.clip(_w(*CUBE_SIZE), 0.6, 1.5))
        m.geom_size[g] = self.nom["geom_size"][g] * s
        m.geom_rbound[g] = self.nom["geom_rbound"][g] * s
        m.geom_aabb[g] = self.nom["geom_aabb"][g] * s
        mass = np.exp(u(*np.log(_w(*CUBE_MASS))))
        m.body_mass[b] = self.nom["body_mass"][b] * mass
        m.body_inertia[b] = self.nom["body_inertia"][b] * mass * s * s
        m.geom_friction[g, 0] = self.nom["geom_friction"][g, 0] * u(*np.clip(_w(*CUBE_FRICTION), 0.3, None))
        for a in range(m.nu):
            kp = self.nom["actuator_gainprm"][a, 0] * u(*_w(*KP))
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = kp, -kp
            m.actuator_biasprm[a, 2] = self.nom["actuator_biasprm"][a, 2] * u(*_w(*DAMPING))
        m.actuator_forcerange[GRIPPER_ACT] = self.nom["actuator_forcerange"][GRIPPER_ACT] * u(*np.clip(_w(*GRIP_FORCE), 0.3, 1.2))
        self.delay = int(r.integers(DELAY_STEPS[0], round(DELAY_STEPS[1] * SCALE) + 1))
        self.buf.clear()
        return {"cube_cm": 2 * 100 * m.geom_size[g, 0], "cube_g": 1000 * m.body_mass[b],
                "friction": m.geom_friction[g, 0], "grip": m.actuator_forcerange[GRIPPER_ACT, 1], "delay_ms": 10 * self.delay}

    def act(self, a):
        """Action actually applied this control step: the one commanded `delay` steps ago (the first one until then)."""
        a = np.asarray(a, dtype=np.float64).copy()
        self.buf.append(a)
        while len(self.buf) > self.delay + 1:
            self.buf.popleft()
        return self.buf[0]
