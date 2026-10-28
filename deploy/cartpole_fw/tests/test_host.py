"""host.py against a fake Nano that speaks CartPoleServer.ino's bytes and moves the sim twin as the firmware would
(SET_ACCEL held until the next command, x and xdot from the stepper, pole angle since the tare).
  venv/bin/python -m deploy.cartpole_fw.tests.test_host [policy.zip]"""
import math
import struct
import sys
from dataclasses import replace

import numpy as np

from deploy.cartpole_fw import host
from rlsim.cartpole_rig_env import MAX_ACCEL, NOMINAL, CartPoleRigEnv

QUIET = replace(NOMINAL, theta_noise=(0, 0), thetadot_noise=(0, 0))


class FakeNano:
    def __init__(self, seed=0, track="rail"):
        self.env = CartPoleRigEnv(track=track, dr=QUIET, act_hist=3)
        self.env.reset(seed=seed)
        self.inbox, self.out = bytearray(), bytearray()
        self.engaged = self.homed = False
        self.a = 0.0
        self.tare = 0.0
        self.started = False

    def write(self, b):
        self.inbox += b
        while self.inbox:
            c = self.inbox[0]
            if c == host.CMD_SET_ACCEL:
                if len(self.inbox) < 5:
                    return
                if self.engaged and self.homed:
                    self.a = struct.unpack("<f", self.inbox[1:5])[0]
                del self.inbox[:5]
                continue
            del self.inbox[:1]
            if c == host.CMD_READY:
                self.out.append(host.CMD_READY)
            elif c == host.CMD_GET_STATE:
                if self.started:                              # one control period of the plant per state request
                    self.env.step([self.a / MAX_ACCEL])
                self.started = self.homed
                e = self.env
                f = self.engaged | (self.homed << 3)
                self.out += host.STATE.pack(0, e.x_cmd, e.data.qpos[1] - self.tare, e.v_cmd, e.data.qvel[1], f)
            elif c == host.CMD_ENGAGE:
                self.engaged = True
            elif c == host.CMD_DISENGAGE:
                self.engaged = self.homed = False
            elif c == host.CMD_TARE:
                # the real tare is taken with the pole at rest, i.e. at the true vertical to within the bearing's
                # static friction; the sim's reset angle (+-0.05 rad, already swinging) is not a rest, so tare at 0.
                # Encoder zero error is the policy's job (CartPoleDR.theta_bias), not this protocol test's.
                self.tare = 0.0
                self.out.append(host.CMD_TARE)
            elif c == host.CMD_HOME:
                if not self.engaged:
                    self.out.append(host.NAK)
                else:
                    self.homed = True
                    self.out.append(host.CMD_HOME)

    def read(self, n):
        b, self.out = bytes(self.out[:n]), self.out[n:]
        return b


def test_obs_matches_sim():
    nano = FakeNano(seed=3)
    rig = host.Rig(nano)
    rig.tare()
    rig.engage()
    rig.home()
    ob = host.ObsBuilder("rail", 3)
    rng = np.random.default_rng(0)
    rig.state()
    for k in range(60):
        a = float(rng.uniform(-1, 1))
        rig.accel(a * MAX_ACCEL)
        ob.push(a)
        o_host = ob(rig.state())
        o_sim = nano.env._obs()
        assert np.allclose(o_host[[0, 3, 4, 5, 6, 7]], o_sim[[0, 3, 4, 5, 6, 7]], atol=1e-6), (k, o_host, o_sim)
        assert abs(math.atan2(o_host[1], o_host[2]) - math.atan2(o_sim[1], o_sim[2])) < 2e-3   # sim quantizes (AS5600)
    print("obs matches the sim term for term")


def test_refusals():
    rig = host.Rig(FakeNano())
    try:
        rig.home()
    except RuntimeError:
        print("home before engage is refused")
    else:
        raise AssertionError("home before engage was accepted")


def test_policy_through_host(path, n=10):
    from stable_baselines3 import SAC
    model = SAC.load(path, device="cpu")
    pol = lambda o: model.predict(o, deterministic=True)[0][0]
    ok_host = ok_sim = 0
    for seed in range(n):
        nano = FakeNano(seed=100 + seed)
        t = [0.0]                                             # fake clock, advanced by sleep
        rows = host.run(host.Rig(nano), pol, 10.0, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + max(s, 1e-3)))
        up = [abs(r["pole"] % (2 * math.pi) - math.pi) < math.radians(12) for r in rows]
        ok_host += all(up[-150:])
        env = CartPoleRigEnv(track="rail", dr=QUIET, act_hist=3)
        o, _ = env.reset(seed=100 + seed)
        ups = []
        for _ in range(500):
            o, *_, info = env.step(model.predict(o, deterministic=True)[0])
            ups.append(info["upright"])
        ok_sim += all(ups[-150:])
    print(f"policy through host + fake Nano: {ok_host}/{n} swing-ups held, same seeds in the sim: {ok_sim}/{n}")
    assert ok_host >= ok_sim - 1


if __name__ == "__main__":
    test_obs_matches_sim()
    test_refusals()
    if len(sys.argv) > 1:
        test_policy_through_host(sys.argv[1])
