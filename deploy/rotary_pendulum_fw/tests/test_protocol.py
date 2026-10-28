"""Host <-> firmware bytes without a rig: rlsim/rotary_pendulum_real_interface.py against a fake serial port that
answers like LowLevelServer.ino (same command bytes, same 20-byte little-endian state, same sign flip).
  venv/bin/python -m deploy.rotary_pendulum_fw.tests.test_protocol"""
import math
import struct
from unittest import mock

import numpy as np

import rlsim.rotary_pendulum_real_interface as rif

STEPS_PER_REV = 200 * 16          # StepperUtils.h


class FakeRig:
    """The firmware's command handler over a byte stream. Internal (unflipped) state: motor steps, pendulum rad."""

    def __init__(self, *a, **k):
        self.inbox, self.out = bytearray(), bytearray()
        self.steps, self.pen, self.engaged, self.accels = 0, 0.0, False, []

    def write(self, b):
        self.inbox += b
        while self.inbox:
            c = self.inbox[0]
            if c == rif.CMD_SET_ACCEL:
                if len(self.inbox) < 5:
                    return
                if self.engaged:
                    self.accels.append(struct.unpack("<f", self.inbox[1:5])[0])
                del self.inbox[:5]
                continue
            del self.inbox[:1]
            if c == rif.CMD_READY:
                self.out += bytes([rif.CMD_READY])
            elif c == rif.CMD_GET_STATE:
                pos = self.steps / STEPS_PER_REV * 2 * math.pi
                self.out += struct.pack("<Iffff", 123456, -pos, -self.pen, -0.5, -1.25)   # firmware flips signs (internal vel 0.5, 1.25)
            elif c == rif.CMD_ENGAGE_MOTOR:
                self.engaged = True
            elif c == rif.CMD_DISENGAGE_MOTOR:
                self.engaged = False

    def read(self, n):
        r, self.out = bytes(self.out[:n]), self.out[n:]
        return r

    def flush(self):
        pass

    def reset_input_buffer(self):
        self.out.clear()

    def close(self):
        pass


def test_protocol():
    rig = FakeRig()
    with mock.patch.object(rif.serial, "Serial", return_value=rig), mock.patch.object(rif.time, "sleep"):
        ci = rif.RealControlInterface("/dev/fake").open()
        assert rig.engaged
        rig.steps, rig.pen = -STEPS_PER_REV // 8, -math.pi          # arm +45 deg, pendulum half a turn from the tare
        obs = ci.read_sensors()
        assert np.allclose(obs, [math.pi / 4, 0.0, 1.0, -0.5, -1.25], atol=1e-6), obs   # upright: sin 0, cos 1
        rig.pen = 0.0                                               # hanging, as at the tare
        assert np.allclose(ci.read_sensors()[1:3], [0.0, -1.0], atol=1e-6)
        ci.write_actuators(np.array([0.5]))
        ci.write_actuators(np.array([-2.0]))                       # clipped
        # the firmware applies SET_ACCEL to its raw step count, which GET_STATE reports negated
        assert np.allclose(rig.accels, [-0.5 * rif.MAX_ACCEL_RAD_S2, rif.MAX_ACCEL_RAD_S2])
        ci.close()
        assert not rig.engaged


if __name__ == "__main__":
    test_protocol()
    print("ok")
