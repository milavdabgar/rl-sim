"""
Real-hardware `ControlInterface` for the rotary inverted pendulum
(sim-to-real prep, written before any hardware exists so the integration
risk is retired now rather than at grant-deadline time). Once the SSIP
rig is built, swapping `SimControlInterface` for `RealControlInterface`
in a `ControlBridge` should be the ONLY code change needed to run a
trained policy on real hardware - that's the entire point of the
`ControlInterface` abstraction (rlsim/control_bridge.py).

Speaks the real binary serial protocol documented in
`references/rotary-inverted-pendulum`'s `LowLevelServer.ino` firmware /
`lowlevel_client.py` (re-implemented here, not imported - this project
has no hardware to test against yet, so owning the exact bytes matters):
    0x01 READY         -> board echoes 0x01
    0x02 GET_STATE     -> 20 bytes: uint32 time_us, then 4x float32
                          (motor_pos_rad, pendulum_pos_rad, motor_vel_rad_s,
                          pendulum_vel_rad_s), little-endian
    0x03 SET_ACCEL     -> + float32 commanded angular acceleration (rad/s^2)
    0x04 ENGAGE_MOTOR
    0x05 DISENGAGE_MOTOR
    0x06 TARE_PENDULUM -> re-zero pendulum angle to current AS5600 reading
    0x08 ZERO_MOTOR    -> re-zero motor step counter to current position

Action semantics deliberately differ from how the sim implements the
same normalized action, and this is correct, not a bug: the sim
(`rotary_pendulum_env.py`) manually integrates accel -> velocity -> a
position target each control tick, because gymnasium's MuJoCo stepping
has no notion of an onboard motion-profile controller. The REAL rig's
firmware runs an actual AccelStepper motion planner onboard, so the
correct real-hardware behavior is to send the same instantaneous
commanded acceleration directly via CMD_SET_ACCEL and let the firmware's
own (better, real-time) integration handle the ramp - not to reimplement
the sim's host-side integration over serial, which would double up on
(and likely fight) the firmware's own accel-mode motion planner.

WHAT REMAINS UNVERIFIED UNTIL REAL HARDWARE EXISTS (do not treat this
file as more validated than it is):
  - Sign/zero convention of the real AS5600 pendulum reading relative to
    this project's own theta convention (theta=0 upright, see
    rotary_pendulum_env.py). `_PENDULUM_TARE_AT_HANG` below assumes the
    operator tares the pendulum encoder while it hangs at rest (the
    natural calibration procedure) - if the real rig's tare convention
    ends up different, `_to_theta()` is the one place that needs fixing.
  - Actual serial round-trip latency at the real 50Hz control rate on
    real hardware (the DR-modeled action_latency_range in
    train_rotary_pendulum.py is a guess informed by the reference
    project's own measured ~30ms, not a measurement of THIS integration).
  - Whether AS5600/step-counter units and scale factors match exactly -
    verify against a real GET_STATE reading before trusting any number
    here beyond the byte-level protocol itself.
"""

import math
import struct
import threading
import time

import numpy as np
import serial

from rlsim.control_bridge import ControlInterface

CMD_READY = 0x01
CMD_GET_STATE = 0x02
CMD_SET_ACCEL = 0x03
CMD_ENGAGE_MOTOR = 0x04
CMD_DISENGAGE_MOTOR = 0x05
CMD_TARE_PENDULUM = 0x06
CMD_ZERO_MOTOR = 0x08

_STATE_STRUCT = struct.Struct("<Iffff")  # time_us, motor_pos, pen_pos, motor_vel, pen_vel
_STATE_SIZE = _STATE_STRUCT.size

MAX_ACCEL_RAD_S2 = 150.0  # matches rotary_pendulum_env.py - same action scale
# LowLevelServer.ino negates positions and velocities on GET_STATE output but applies SET_ACCEL to its raw step
# count unchanged, so a positive raw command makes the REPORTED arm angle fall. Commands are sent in the reported
# (sim) frame by negating them here. Read from the firmware source, not a rig: power-on check 4 in
# deploy/rotary_pendulum_fw/README.md confirms it (a positive action must raise the reported arm angle).
ACCEL_SIGN = -1.0


class RealControlInterface(ControlInterface):
    """Drives the real rotary-pendulum rig over serial, presenting the same
    5-dim observation ([motor_pos, sin(theta), cos(theta), motor_vel,
    pendulum_vel]) and 1-dim normalized action ([-1, 1]) contract as
    `RotaryInvertedPendulumEnv`, so a `ControlBridge` built against the sim
    interface needs zero changes to run on real hardware.
    """

    def __init__(self, port: str, baud: int = 2_000_000, timeout: float = 0.5):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        self._lock = threading.Lock()
        self.action_dim = 1

    def open(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=self.timeout)
        time.sleep(2.0)  # bootloader reset on serial open takes ~2s
        self._ser.reset_input_buffer()
        if not self._wait_until_ready():
            raise RuntimeError(
                f"Rig on {self.port} did not respond to READY - check power/flash/wiring.")
        self._write(bytes([CMD_ENGAGE_MOTOR]), flush=True)
        return self

    def _wait_until_ready(self, retries=5, retry_delay_s=0.5):
        for _ in range(retries):
            with self._lock:
                self._ser.reset_input_buffer()
                self._ser.write(bytes([CMD_READY]))
                self._ser.flush()
                resp = self._ser.read(1)
            if resp == bytes([CMD_READY]):
                return True
            time.sleep(retry_delay_s)
        return False

    def _write(self, payload: bytes, flush: bool):
        with self._lock:
            self._ser.write(payload)
            if flush:
                self._ser.flush()

    def _to_theta(self, pendulum_pos_rad: float) -> float:
        """Real AS5600 reading -> this project's theta convention (0 =
        upright). ASSUMES the operator tared the pendulum (CMD_TARE_PENDULUM)
        while it was hanging at rest - matching rotary_pendulum_env.py's own
        qpos=0-at-hang convention, so the same wrap_to_pi(raw - pi) transform
        applies. VERIFY this against a real tare + a real GET_STATE reading
        before trusting it - see module docstring.
        """
        return (pendulum_pos_rad - math.pi + math.pi) % (2.0 * math.pi) - math.pi

    def read_sensors(self):
        with self._lock:
            self._ser.write(bytes([CMD_GET_STATE]))
            self._ser.flush()
            buf = self._ser.read(_STATE_SIZE)
        if len(buf) != _STATE_SIZE:
            raise RuntimeError(
                f"get_state: expected {_STATE_SIZE} bytes, got {len(buf)} - "
                "rig disconnected, wrong baud, or firmware not flashed.")
        _time_us, motor_pos, pen_pos_raw, motor_vel, pen_vel = _STATE_STRUCT.unpack(buf)
        theta = self._to_theta(pen_pos_raw)
        return np.array(
            [motor_pos, math.sin(theta), math.cos(theta), motor_vel, pen_vel],
            dtype=np.float64,
        )

    def write_actuators(self, action) -> None:
        accel_rad_s2 = float(np.clip(action[0], -1.0, 1.0)) * MAX_ACCEL_RAD_S2 \
            if hasattr(action, "__len__") else float(action) * MAX_ACCEL_RAD_S2
        payload = bytes([CMD_SET_ACCEL]) + struct.pack("<f", ACCEL_SIGN * accel_rad_s2)
        self._write(payload, flush=False)  # matches lowlevel_client.py's own
        # no-flush rationale: a 5-byte payload at 50-100Hz never backs up a
        # 2Mbaud link, and skipping flush removes ~1ms of per-tick overhead.

    def emergency_stop(self) -> None:
        self._write(bytes([CMD_DISENGAGE_MOTOR]), flush=True)

    def close(self) -> None:
        if self._ser is not None:
            try:
                self.emergency_stop()
            except Exception:
                pass
            self._ser.close()
            self._ser = None
