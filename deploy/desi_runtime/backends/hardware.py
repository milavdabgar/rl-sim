"""Real Desi-Lite: Raspberry Pi 5 -> USB-CAN adapter -> B-G431B-ESC1 drivers (Recoil FOC firmware), BNO085 IMU.
(planning/desi-biped/DESIGN.md)

Done here: joint calibration (direction, zero offset, CAN bus/id per joint, from a YAML file), IMU mounting
rotation into the policy's base frame, per-motor staleness watchdog, and the read/write the controller needs.
Not done: the bytes on the wire. Recoil's CAN frame layout lives in Berkeley's berkeley_humanoid_lite_lowlevel
package, which is an unchecked-out submodule in references/berkeley-humanoid-lite. RecoilBus.encode_setpoint /
decode_feedback raise NotImplementedError until that layout is copied from the firmware, not guessed.
Measure each joint's direction and zero offset on the gantry with tools in this package before the first POLICY run.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..obs import RobotState
from .base import Backend


@dataclass
class JointCal:
    name: str
    bus: str          # e.g. "can0"
    can_id: int
    direction: int    # +1 / -1: motor angle sign vs the simulator's joint axis
    offset: float     # rad: simulator angle = direction * motor angle + offset (zero pose from the calibration jig)
    lower: float      # rad, simulator frame: hard limits checked on every read and used to clip targets
    upper: float


def load_calibration(path, joint_names):
    cfg = yaml.safe_load(Path(path).read_text())
    by_name = {j["name"]: j for j in cfg["joints"]}
    missing = [j for j in joint_names if j not in by_name]
    if missing:
        raise ValueError(f"calibration {path} has no entry for {missing}")
    cals = [JointCal(**{k: by_name[j][k] for k in JointCal.__dataclass_fields__}) for j in joint_names]
    imu_r = np.asarray(cfg.get("imu_to_base_quat_wxyz", [1, 0, 0, 0]), np.float64)
    return cals, imu_r / np.linalg.norm(imu_r), cfg


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def _rotate(q, v):
    return _qmul(_qmul(q, np.r_[0.0, v]), q * np.array([1, -1, -1, -1]))[1:]


class RecoilBus:
    """One CAN interface (python-can socketcan). Frame encode/decode must be filled in from the Recoil firmware."""

    def __init__(self, channel: str):
        import can   # pip install python-can (not needed for the simulator backend)
        self.bus = can.interface.Bus(channel=channel, interface="socketcan")

    def encode_setpoint(self, can_id: int, q_motor: float, kp: float, kd: float):
        raise NotImplementedError("copy the Recoil set-point frame layout from the firmware")

    def decode_feedback(self, msg):
        """-> (can_id, q_motor [rad], qd_motor [rad/s]) or None for frames that are not joint feedback."""
        raise NotImplementedError("copy the Recoil feedback frame layout from the firmware")

    def send(self, msg):
        self.bus.send(msg, timeout=0.001)

    def poll(self):
        while (msg := self.bus.recv(timeout=0.0)) is not None:
            yield msg


class HardwareBackend(Backend):
    realtime = True

    def __init__(self, spec, calibration_yaml, imu, stale_s: float = 0.02):
        """imu: object with .read() -> (quat_wxyz in the IMU's world frame, gyro [rad/s] in the IMU frame)."""
        self.spec = spec
        self.cal, self.imu_to_base, _ = load_calibration(calibration_yaml, spec.joint_names)
        self.imu = imu
        self.stale_s = stale_s
        self.buses = {c.bus: RecoilBus(c.bus) for c in self.cal}
        self.index = {(c.bus, c.can_id): i for i, c in enumerate(self.cal)}
        n = len(self.cal)
        self.dir = np.array([c.direction for c in self.cal], np.float32)
        self.off = np.array([c.offset for c in self.cal], np.float32)
        self.joint_limits = np.array([[c.lower, c.upper] for c in self.cal], np.float32)
        self.q, self.qd = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        self.stamp = np.zeros(n)

    def read(self) -> RobotState:
        now = time.monotonic()
        for name, bus in self.buses.items():
            for msg in bus.poll():
                fb = bus.decode_feedback(msg)
                if fb is None:
                    continue
                i = self.index.get((name, fb[0]))
                if i is not None:
                    self.q[i] = self.dir[i] * fb[1] + self.off[i]
                    self.qd[i] = self.dir[i] * fb[2]
                    self.stamp[i] = now
        q, qd = self.q.copy(), self.qd.copy()
        stale = now - self.stamp > self.stale_s
        q[stale] = np.nan          # the controller trips on non-finite values -> DAMP, naming no joint, so log it here
        if stale.any():
            print(f"[hw] stale joints: {[self.cal[i].name for i in np.flatnonzero(stale)]}", flush=True)
        quat_imu, gyro_imu = self.imu.read()
        # base orientation = IMU orientation composed with the fixed IMU->base mounting rotation; gyro rotated likewise
        quat_b = _qmul(np.asarray(quat_imu, np.float64), self.imu_to_base)
        gyro_b = _rotate(self.imu_to_base * np.array([1, -1, -1, -1]), np.asarray(gyro_imu, np.float64))
        return RobotState(q=q, qd=qd, quat_wxyz=quat_b.astype(np.float32), gyro=gyro_b.astype(np.float32), t=now)

    def write(self, q_target, kp, kd):
        for i, c in enumerate(self.cal):
            q_motor = (float(q_target[i]) - self.off[i]) * self.dir[i]
            self.buses[c.bus].send(self.buses[c.bus].encode_setpoint(c.can_id, q_motor, float(kp[i]), float(kd[i])))

    def close(self):
        n = len(self.cal)
        try:     # leave the motors limp, never holding the last policy target
            self.write(self.q, np.zeros(n), np.full(n, 1.0))
        finally:
            for b in self.buses.values():
                b.bus.shutdown()
