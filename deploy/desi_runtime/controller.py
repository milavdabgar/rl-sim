"""25 Hz policy loop with a safety state machine. Hardware-agnostic: talks to a Backend (backends/base.py).

Modes
  DAMP    kp = 0, small kd on every joint: the robot goes limp but slowly. Entry mode, and where any fault latches.
  STAND   PD to the policy's default pose, ramped from wherever the joints are over `stand_ramp_s` seconds.
  POLICY  q_target = default + action_scale * a, the env's JointPositionAction (use_default_offset) on the robot.

Faults (latched; only reset_fault() clears them, after a human has looked): base tilt beyond `max_tilt_deg`,
non-finite sensor values or actions, a joint faster than `max_joint_vel`, or `max_overruns` consecutive late ticks.
Commands are clipped to the ranges the policy saw in training and rate-limited, so a joystick spike can't jump them.
"""
import enum
import time
from dataclasses import dataclass

import numpy as np

from .obs import ObsBuilder, RobotState, TaskInputs, projected_gravity
from .policy import OnnxPolicy
from .spec import PolicySpec


class Mode(enum.Enum):
    DAMP = 0
    STAND = 1
    POLICY = 2


@dataclass
class SafetyCfg:
    max_tilt_deg: float = 50.0
    max_joint_vel: float = 25.0       # rad/s; training velocity limit is 10, so 25 means sensors or control went wrong
    damp_kd: float = 1.0
    stand_ramp_s: float = 2.0
    max_cmd_accel: tuple = (1.0, 0.5, 2.0)   # vx, vy [m/s^2], wz [rad/s^2]
    max_overruns: int = 5             # consecutive ticks later than half a period


class Controller:
    def __init__(self, spec: PolicySpec, backend, safety: SafetyCfg = None):
        self.spec, self.backend, self.safety = spec, backend, safety or SafetyCfg()
        self.policy = OnnxPolicy(spec.onnx_path)
        assert self.policy.obs_dim == spec.obs_dim and self.policy.action_dim == spec.action_dim
        self.obs_builder = ObsBuilder(spec)
        n = len(spec.joint_names)
        self.last_action = np.zeros(n, np.float32)
        self.mode, self.fault = Mode.DAMP, None
        self.task = TaskInputs()
        self._cmd = np.zeros(3, np.float32)
        self._stand_from, self._stand_t = None, 0.0
        self._overruns = 0
        lim = getattr(backend, "joint_limits", None)
        self.q_lo, self.q_hi = (lim[:, 0], lim[:, 1]) if lim is not None else (np.full(n, -np.inf), np.full(n, np.inf))
        r = spec.command_ranges
        self._cmd_lo = np.array([r["lin_vel_x"][0], r["lin_vel_y"][0], r["ang_vel_z"][0]], np.float32)
        self._cmd_hi = np.array([r["lin_vel_x"][1], r["lin_vel_y"][1], r["ang_vel_z"][1]], np.float32)
        self.last_obs = None

    # ---- operator interface ------------------------------------------------------------------------------------
    def request(self, mode: Mode):
        if self.fault and mode != Mode.DAMP:
            raise RuntimeError(f"fault latched ({self.fault}); call reset_fault() first")
        if mode == Mode.STAND and self.mode != Mode.STAND:
            self._stand_from, self._stand_t = None, 0.0
        if mode == Mode.POLICY:
            if self.mode != Mode.STAND or self._stand_t < self.safety.stand_ramp_s:
                raise RuntimeError("enter POLICY only from a completed STAND")
            self.last_action[:] = 0.0      # the env resets last_action to 0 with the episode
            self._cmd[:] = 0.0
        self.mode = mode

    def reset_fault(self):
        self.fault = None

    def set_command(self, vx=0.0, vy=0.0, wz=0.0):
        self.task.vel_cmd = np.clip(np.array([vx, vy, wz], np.float32), self._cmd_lo, self._cmd_hi)

    # ---- one control tick ----------------------------------------------------------------------------------------
    def tick(self) -> dict:
        sp, sf, dt = self.spec, self.safety, self.spec.control_dt
        s: RobotState = self.backend.read()
        self._check(s)
        if self.mode == Mode.DAMP:
            n = len(sp.joint_names)
            self.backend.write(s.q, np.zeros(n, np.float32), np.full(n, sf.damp_kd, np.float32))
            return {"mode": self.mode.name, "fault": self.fault}
        if self.mode == Mode.STAND:
            if self._stand_from is None:
                self._stand_from = s.q.copy()
            self._stand_t += dt
            a = min(1.0, self._stand_t / sf.stand_ramp_s)
            target = (1 - a) * self._stand_from + a * sp.default_joint_pos
            self.backend.write(np.clip(target, self.q_lo, self.q_hi), sp.joint_kp, sp.joint_kd)
            return {"mode": self.mode.name, "ramp": a}
        # POLICY: rate-limit the command towards the requested one, observe, infer, act
        step = np.asarray(sf.max_cmd_accel, np.float32) * dt
        self._cmd += np.clip(self.task.vel_cmd - self._cmd, -step, step)
        task = TaskInputs(**{**self.task.__dict__, "vel_cmd": self._cmd.copy()})
        obs = self.obs_builder.build(s, task, self.last_action)
        action = self.policy(obs)
        if not np.all(np.isfinite(action)):
            return self._trip("non-finite action")
        self.last_action = action
        self.last_obs = obs
        target = sp.default_joint_pos + sp.action_scale * action
        self.backend.write(np.clip(target, self.q_lo, self.q_hi), sp.joint_kp, sp.joint_kd)
        return {"mode": self.mode.name, "cmd": self._cmd.copy()}

    def _check(self, s: RobotState):
        if self.fault:
            return
        if not all(np.all(np.isfinite(x)) for x in (s.q, s.qd, s.quat_wxyz, s.gyro)):
            self._trip("non-finite sensor value")
        elif projected_gravity(s.quat_wxyz)[2] > -np.cos(np.radians(self.safety.max_tilt_deg)):
            self._trip(f"tilt beyond {self.safety.max_tilt_deg} deg")
        elif np.max(np.abs(s.qd)) > self.safety.max_joint_vel:
            j = int(np.argmax(np.abs(s.qd)))
            self._trip(f"{self.spec.joint_names[j]} at {s.qd[j]:.1f} rad/s")

    def _trip(self, why):
        self.fault, self.mode = why, Mode.DAMP
        return {"mode": self.mode.name, "fault": why}

    # ---- fixed-rate loop ------------------------------------------------------------------------------------------
    def run(self, seconds: float, on_tick=None, realtime: bool = None):
        """Tick at control_hz for `seconds`. Simulated backends advance their own clock (realtime=False by default);
        hardware backends are paced against perf_counter with absolute deadlines, counting overruns."""
        dt = self.spec.control_dt
        realtime = getattr(self.backend, "realtime", True) if realtime is None else realtime
        n = int(round(seconds / dt))
        next_t = time.perf_counter()
        for k in range(n):
            info = self.tick()
            if on_tick:
                on_tick(k, info, self)
            self.backend.advance(dt)
            if realtime:
                next_t += dt
                late = time.perf_counter() - next_t
                if late > dt / 2:
                    self._overruns += 1
                    if self._overruns >= self.safety.max_overruns and not self.fault:
                        self._trip(f"{self._overruns} consecutive overruns")
                    next_t = time.perf_counter()
                else:
                    self._overruns = 0
                    time.sleep(max(0.0, -late))
