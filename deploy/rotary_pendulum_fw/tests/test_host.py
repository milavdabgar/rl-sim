"""host.py against a fake LowLevelServer that moves the sim pendulum as the firmware would (SET_ACCEL held until the
next command, one 20 ms control period per GET_STATE, reported state already sign-flipped to the sim frame), with the
deployed world-model policy. Checks the plumbing: the host must do as well as the same policy stepped in the sim.
  venv/bin/python -m deploy.rotary_pendulum_fw.tests.test_host
"""
import math
import struct
from unittest import mock

import numpy as np

import rlsim.rotary_pendulum_real_interface as rif
from deploy.rotary_pendulum_fw import host
from rlsim.rotary_pendulum_env import MAX_ACCEL_RAD_S2, RotaryInvertedPendulumEnv


class FakeBoard:
    def __init__(self, seed):
        self.env = RotaryInvertedPendulumEnv()
        self.env.reset(seed=seed)
        self.inbox, self.out, self.a, self.started = bytearray(), bytearray(), 0.0, False

    def write(self, b):
        self.inbox += b
        while self.inbox:
            c = self.inbox[0]
            if c == rif.CMD_SET_ACCEL:
                if len(self.inbox) < 5:
                    return
                self.a = rif.ACCEL_SIGN * struct.unpack("<f", self.inbox[1:5])[0] / MAX_ACCEL_RAD_S2
                self.started = True
                del self.inbox[:5]
                continue
            del self.inbox[:1]
            if c in (rif.CMD_READY, rif.CMD_TARE_PENDULUM):
                self.out.append(c)
            elif c == rif.CMD_GET_STATE:
                if self.started:
                    self.env.step([self.a])
                e, m = self.env, self.env
                self.out += struct.pack("<Iffff", 0, e.data.qpos[m._motor_qpos_adr], e.data.qpos[m._pendulum_qpos_adr],
                                        e.data.qvel[m._motor_qvel_adr], e.data.qvel[m._pendulum_qvel_adr])

    def read(self, n):
        b, self.out = bytes(self.out[:n]), self.out[n:]
        return b

    def flush(self):
        pass

    def reset_input_buffer(self):
        self.out.clear()

    def close(self):
        pass


def test_policy_through_host(n=6):
    pol = host.BeliefPolicy()
    ok_host = ok_sim = 0
    for seed in range(n):
        board = FakeBoard(200 + seed)
        board.env.data.qvel[:] = 0.0                     # hanging at rest, so wait_still returns
        with mock.patch.object(rif.serial, "Serial", lambda *a, **k: board), mock.patch.object(rif.time, "sleep"):
            iface = rif.RealControlInterface("fake").open()
        t = [0.0]
        rows = host.run(iface, pol, 8.0, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + max(s, 1e-3)))
        ok_host += all(abs(r["theta"]) < math.radians(15) for r in rows[-150:])
        env = RotaryInvertedPendulumEnv()
        o, _ = env.reset(seed=200 + seed)
        env.data.qvel[:] = 0.0
        o = env._get_obs()
        pol.reset()
        ups = []
        for _ in range(len(rows)):
            o, *_, info = env.step([pol(o)])
            ups.append(info["upright"])
        ok_sim += all(ups[-150:])
    print(f"world-model policy through host + fake board: {ok_host}/{n} held upright, same seeds in the sim: {ok_sim}/{n}")
    assert ok_host >= ok_sim - 1


if __name__ == "__main__":
    test_policy_through_host()
