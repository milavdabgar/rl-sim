"""Closed-loop MuJoCo stand-in for the robot (sim-to-sim check of the runtime on the CPU, no Isaac / GPU needed).

The model is Berkeley's MJCF (experiments/campaign/results_desi/mjcf) changed to the Desi-Lite 8108 build the policies
trained on: per-joint torque limits, PD gains and armature from the policy spec, +0.3 kg on the hip-pitch and knee-pitch
links (D8108 motors). The PD runs as a MuJoCo affine actuator (tau = kp q* - kp q - kd qd, force-clamped) under the
implicitfast integrator, the closest match to Isaac's implicit PD drive. New targets reach the motors `latency_s` late.
`gantry = True` pins the base where it is (as the real robot hangs from its stand while the joints ramp to the default
pose); PD at the default pose alone cannot balance this biped, it tips over in ~2 s.
"""
from pathlib import Path

import mujoco
import numpy as np

from ..obs import RobotState
from .base import Backend

MJCF = Path(__file__).resolve().parents[3] / "experiments/campaign/results_desi/mjcf/bhl_scene.xml"
UPGRADE_MASS = {"leg_left_hip_pitch": 0.3, "leg_right_hip_pitch": 0.3, "leg_left_knee_pitch": 0.3,
                "leg_right_knee_pitch": 0.3}


class MujocoBackend(Backend):
    realtime = False

    def __init__(self, spec, physics_dt: float = 0.001, latency_s: float = 0.0, effort_scale=1.0,
                 extra_base_kg: float = 0.0, mjcf: Path = MJCF, seed: int = 0):
        self.spec = spec
        self.m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.d = mujoco.MjData(self.m)
        m = self.m
        m.opt.timestep = physics_dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.rng = np.random.default_rng(seed)
        names = spec.joint_names
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in names]
        self.aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in names]
        assert min(self.jid) >= 0 and min(self.aid) >= 0, "joint/actuator names differ between spec and MJCF"
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.joint_limits = np.array([m.jnt_range[j] for j in self.jid], dtype=np.float32)
        effort = spec.effort_limit * np.broadcast_to(np.asarray(effort_scale, np.float32), spec.effort_limit.shape)
        for i, a in enumerate(self.aid):
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_ctrllimited[a] = 0
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = (-effort[i], effort[i])
            m.dof_armature[self.vadr[i]] = spec.armature[i]
        for body, kg in UPGRADE_MASS.items():
            self._add_mass(body, kg)
        if extra_base_kg:
            self._add_mass("base", extra_base_kg)
        s0 = m.nu * 3     # sensor block after jointpos/jointvel/jointactuatorfrc, as in Berkeley's simulator
        self._quat = slice(s0, s0 + 4)
        self._gyro = slice(s0 + 4, s0 + 7)
        assert m.sensor_type[3 * m.nu] == mujoco.mjtSensor.mjSENS_FRAMEQUAT, "unexpected sensor layout"
        self.latency_s = latency_s
        self._pending = None
        self.t = 0.0
        self.gantry = False
        self.reset()

    def _add_mass(self, body, kg):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, body)
        scale = (self.m.body_mass[b] + kg) / self.m.body_mass[b]
        self.m.body_mass[b] += kg
        self.m.body_inertia[b] *= scale

    def reset(self, base_yaw: float = 0.0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.spec.default_joint_pos
        d.qpos[3:7] = [np.cos(base_yaw / 2), 0, 0, np.sin(base_yaw / 2)]
        lo, hi = -0.5, 1.0                 # highest base height at which the feet touch the floor (bisection)
        for _ in range(40):
            d.qpos[2] = (lo + hi) / 2
            mujoco.mj_forward(m, d)
            touching = any(min(c.dist for c in d.contact[:d.ncon]) <= 0.0 for _ in [0]) if d.ncon else False
            lo, hi = (d.qpos[2], hi) if touching else (lo, d.qpos[2])
        d.qpos[2] = lo
        mujoco.mj_forward(m, d)
        self._hold = d.qpos[0:7].copy()
        self.write(self.spec.default_joint_pos, self.spec.joint_kp, self.spec.joint_kd)
        self._apply(self._pending[1:])
        self._pending = None
        self.t = 0.0

    def read(self) -> RobotState:
        d = self.d
        return RobotState(q=d.qpos[self.qadr].astype(np.float32), qd=d.qvel[self.vadr].astype(np.float32),
                          quat_wxyz=d.sensordata[self._quat].astype(np.float32),
                          gyro=d.sensordata[self._gyro].astype(np.float32), t=self.t)

    def write(self, q_target, kp, kd):
        self._pending = (self.t + self.latency_s, np.asarray(q_target, np.float64), np.asarray(kp, np.float64),
                         np.asarray(kd, np.float64))

    def _apply(self, cmd):
        q_target, kp, kd = cmd
        for i, a in enumerate(self.aid):
            self.m.actuator_gainprm[a, 0] = kp[i]
            self.m.actuator_biasprm[a, :3] = (0.0, -kp[i], -kd[i])
            self.d.ctrl[a] = q_target[i]

    def advance(self, dt: float):
        for _ in range(int(round(dt / self.m.opt.timestep))):
            if self._pending is not None and self.t >= self._pending[0] - 1e-9:
                self._apply(self._pending[1:])
                self._pending = None
            mujoco.mj_step(self.m, self.d)
            if self.gantry:
                self.d.qpos[0:7] = self._hold
                self.d.qvel[0:6] = 0.0
            self.t += self.m.opt.timestep

    # ---- test helpers -------------------------------------------------------------------------------------------
    def push(self, vx: float, vy: float):
        """Isaac's push_by_setting_velocity: add a planar velocity to the base."""
        self.d.qvel[0] += vx
        self.d.qvel[1] += vy

    def base_pos(self):
        return self.d.qpos[0:3].copy()

    def base_lin_vel_b(self):
        from ..obs import quat_rotate_inverse
        return quat_rotate_inverse(self.d.qpos[3:7], self.d.qvel[0:3])
