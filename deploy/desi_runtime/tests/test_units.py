"""Offline unit checks (no simulator): obs layout of every exported policy, gravity projection, goto command, safety.

  venv/bin/python -m deploy.desi_runtime.tests.test_units
"""
from pathlib import Path

import numpy as np

from ..controller import Controller, Mode
from ..obs import ObsBuilder, RobotState, TaskInputs, goto_command, projected_gravity
from ..spec import load_spec

POLICIES = Path(__file__).resolve().parents[3] / "results/policies"


def test_layouts():
    for j in sorted(POLICIES.glob("desi_*.json")):
        spec = load_spec(j)
        b = ObsBuilder(spec)
        n = len(spec.joint_names)
        s = RobotState(q=spec.default_joint_pos.copy(), qd=np.zeros(n, np.float32),
                       quat_wxyz=np.array([1, 0, 0, 0], np.float32), gyro=np.zeros(3, np.float32))
        task = TaskInputs(vel_cmd=np.array([0.4, 0, 0], np.float32), reach_target=np.zeros(3, np.float32),
                          box_rel_shoulder=np.array([0.24, -0.11, -0.2], np.float32))
        o = b.build(s, task, np.zeros(n, np.float32))
        assert o.shape == (spec.obs_dim,) and o.dtype == np.float32
        assert np.allclose(o[b.slices["projected_gravity"]], [0, 0, -1])
        assert np.allclose(o[b.slices["joint_pos_rel"]], 0)
        print(f"  {spec.run}: {spec.obs_dim} = " + " + ".join(f"{f}({sl.stop - sl.start})" for f, sl in b.slices.items()))


def test_gravity():
    th = 0.3                              # roll about x: gravity in the body frame is (0, -sin, -cos)
    q = np.array([np.cos(th / 2), np.sin(th / 2), 0, 0])
    assert np.allclose(projected_gravity(q), [0, -np.sin(th), -np.cos(th)], atol=1e-6)
    th = -0.4                             # pitch about y: (sin, 0, -cos)
    q = np.array([np.cos(th / 2), 0, np.sin(th / 2), 0])
    assert np.allclose(projected_gravity(q), [np.sin(th), 0, -np.cos(th)], atol=1e-6)


def test_goto():
    spec = load_spec(POLICIES / "desi_C328")
    # box at the centre of the reach region, table square to the robot: stand still
    assert np.allclose(goto_command(spec, np.array([0.24, -0.11, -0.2]), 0.0), 0)
    # box 0.5 m further ahead: walk forward, capped at 0.6 m/s; table turned 0.3 rad: turn at 0.3 rad/s
    assert np.allclose(goto_command(spec, np.array([0.74, -0.11, -0.2]), 0.3), [0.6, 0, 0.3])
    # box 10 cm to the left of the region: sidestep left at 1.5 x 0.1 = 0.15 m/s
    assert np.allclose(goto_command(spec, np.array([0.24, -0.01, -0.2]), 0.0), [0, 0.15, 0], atol=1e-6)


class _FakeBackend:
    joint_limits = None
    realtime = False

    def __init__(self, n, tilt=0.0):
        self.n, self.tilt, self.sent = n, tilt, None

    def read(self):
        q = np.array([np.cos(self.tilt / 2), 0, np.sin(self.tilt / 2), 0], np.float32)
        return RobotState(q=np.zeros(self.n, np.float32), qd=np.zeros(self.n, np.float32), quat_wxyz=q,
                          gyro=np.zeros(3, np.float32))

    def write(self, q, kp, kd):
        self.sent = (q, kp, kd)

    def advance(self, dt):
        pass


def test_safety():
    spec = load_spec(POLICIES / "desi_C329")
    be = _FakeBackend(len(spec.joint_names))
    c = Controller(spec, be)
    try:
        c.request(Mode.POLICY)
        raise AssertionError("POLICY allowed without STAND")
    except RuntimeError:
        pass
    c.request(Mode.STAND)
    c.run(c.safety.stand_ramp_s + 0.1)
    assert np.allclose(be.sent[0], spec.default_joint_pos)
    c.request(Mode.POLICY)
    c.set_command(5.0, 0, 0)               # clipped to the training range
    assert c.task.vel_cmd[0] == spec.command_ranges["lin_vel_x"][1]
    c.tick()
    assert c._cmd[0] <= c.safety.max_cmd_accel[0] * spec.control_dt + 1e-6   # rate-limited
    be.tilt = np.radians(60)
    c.tick()
    assert c.mode == Mode.DAMP and c.fault and np.all(be.sent[1] == 0)
    try:
        c.request(Mode.STAND)
        raise AssertionError("fault did not latch")
    except RuntimeError:
        pass


def test_imu_mounting():
    """IMU mounted yawed 90 deg on a base pitched 0.3 rad: the hardware backend must recover the base's gravity and rates."""
    from ..backends.hardware import _qmul, _rotate
    conj = np.array([1, -1, -1, -1])
    q_wb = np.array([np.cos(0.15), 0, np.sin(0.15), 0])              # base pitched 0.3 rad in the world
    q_bi = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])   # IMU orientation in the base frame
    q_wi = _qmul(q_wb, q_bi)                                        # what the IMU reports
    w_b = np.array([0.1, -0.2, 0.3])
    w_i = _rotate(q_bi * conj, w_b)                                 # body rates seen in the IMU frame
    imu_to_base = q_bi * conj                                       # the calibration value for this mounting
    assert np.allclose(projected_gravity(_qmul(q_wi, imu_to_base)), projected_gravity(q_wb), atol=1e-6)
    assert np.allclose(_rotate(imu_to_base * conj, w_i), w_b, atol=1e-9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
