"""What the controller needs from a robot (real or simulated).

read()  -> RobotState in spec.joint_names order: q [rad], qd [rad/s], base quat (w, x, y, z), gyro in the base frame.
write(q_target, kp, kd)   per-joint PD set-points; the motor drivers run tau = kp (q_target - q) - kd qd, clipped to
                          their torque limit, at their own rate (Isaac: every 5 ms physics step, implicit PD).
advance(dt)               simulated backends step physics by dt; hardware backends do nothing (the wall clock moves).
joint_limits              (n, 2) array or None; targets are clipped to it.
realtime                  True for hardware: the controller paces itself against the wall clock.
"""
from abc import ABC, abstractmethod

from ..obs import RobotState


class Backend(ABC):
    joint_limits = None
    realtime = True

    @abstractmethod
    def read(self) -> RobotState: ...

    @abstractmethod
    def write(self, q_target, kp, kd) -> None: ...

    def advance(self, dt: float) -> None:
        pass

    def close(self) -> None:
        pass
