"""Offline checks for the quad runtime (no hardware):  venv/bin/python -m deploy.quad5_runtime.tests.test_units"""
import struct

import numpy as np

from .. import msp
from ..mapping import FcConfig, action_to_channels, thrust_to_throttle
from ..safety import Safety


def test_msp():
    f = msp.set_raw_rc([1500, 1600, 1100, 1400, 1000, 1000, 1000, 1000])
    assert f[:3] == b"$M<" and f[3] == 16 and f[4] == msp.MSP_SET_RAW_RC
    ck = 0
    for b in f[3:-1]:
        ck ^= b
    assert ck == f[-1]
    # a reply split across reads, preceded by junk, followed by a corrupted frame
    payload = struct.pack("<9h", 0, 0, 512, 1476, -738, 164, 0, 0, 0)     # gyro in deg/s x 16.4
    body = bytes([len(payload), msp.MSP_RAW_IMU]) + payload
    ck = 0
    for b in body:
        ck ^= b
    reply = b"xx$M>" + body + bytes([ck])
    bad = b"$M>" + body + bytes([ck ^ 1])
    p = msp.Parser()
    out = p.feed(reply[:7]) + p.feed(reply[7:] + bad)
    assert [(c, ok) for c, _, ok in out] == [(msp.MSP_RAW_IMU, True), (msp.MSP_RAW_IMU, False)]
    g = msp.decode_raw_imu(out[0][1])
    assert np.allclose(g, np.radians([90, -45, 10]))


def test_mapping():
    cfg = FcConfig()
    # thrust curve inversion, with battery sag compensation
    for t in (2.0, 5.9, 14.7):
        us = thrust_to_throttle(t, cfg.v_ref, cfg)
        assert abs(np.interp(us, cfg.throttle_us, cfg.thrust_n) - t) < 1e-6
    assert thrust_to_throttle(5.9, 21.0, cfg) > thrust_to_throttle(5.9, 24.0, cfg)
    hover = 0.6 * 9.81
    ch, thrust, rates = action_to_channels([0, 0.5, -0.5, 0.5], hover, 2.5, cfg.v_ref, cfg)
    assert abs(thrust - hover) < 1e-9 and ch[0] == 1750 and ch[1] == 1250
    assert ch[3] == 1250              # +yaw (nose left in FLU) -> yaw stick left in Betaflight
    ch, thrust, _ = action_to_channels([1, 0, 0, 0], hover, 2.5, cfg.v_ref, cfg)
    assert abs(thrust - 2.5 * hover) < 1e-9
    ch, _, _ = action_to_channels([-1, 0, 0, 0], hover, 2.5, cfg.v_ref, cfg)
    assert ch[2] == cfg.idle_us       # never below airmode idle


def test_safety():
    s = Safety()
    up = [1, 0, 0, 0]
    assert s.check([0, 0, 1], [0, 0, 0], up, 0.01, 23.0) is None
    assert "stale" in s.check([0, 0, 1], [0, 0, 0], up, 0.5, 23.0)
    assert "stale" in s.check([0, 0, 1], [0, 0, 0], up, 0.01, 23.0)     # latched
    s = Safety()
    tilt = [np.cos(np.radians(35)), np.sin(np.radians(35)), 0, 0]        # 70 deg roll
    assert "tilt" in s.check([0, 0, 1], [0, 0, 0], tilt, 0.01, 23.0)
    assert "geofence" in Safety().check([0, 0, 2.5], [0, 0, 0], up, 0.01, 23.0)


def test_motor_telemetry():
    motors = [(15000 + i, 120 * i, 40, 2400, 350, 12) for i in range(4)]
    payload = bytes([4]) + b"".join(struct.pack("<IHBHHH", *m) for m in motors)
    rpm, bad = msp.decode_motor_telemetry(payload)
    assert rpm == [15000.0, 15001.0, 15002.0, 15003.0] and np.allclose(bad, [0, 0.012, 0.024, 0.036])


def test_pick_policy():
    from deploy.quad5_runtime.run_quad import pick_policy
    assert pick_policy(0.030).endswith("Q003") and pick_policy(0.060).endswith("Q048")
    assert pick_policy(0.085).endswith("Q005") and pick_policy(0.110).endswith("Q027")
    try:
        pick_policy(0.130)
        raise AssertionError("no policy is trained for 130 ms")
    except SystemExit:
        pass


def test_policy_files_present():
    """Every policy pick_policy can return has its .onnx and .json (pi_setup.sh push copies exactly these)."""
    import os
    import subprocess
    from deploy.quad5_runtime.run_quad import POLICY_BY_LATENCY
    root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    for _, p in POLICY_BY_LATENCY:
        for ext in (".onnx", ".json"):
            assert os.path.exists(os.path.join(root, p + ext)), f"missing {p}{ext}"
    sh = os.path.join(root, "deploy/quad5_runtime/pi_setup.sh")
    out = subprocess.run(["bash", "-c", "cd " + root + " && awk '/^POLICY_BY_LATENCY = \\[/,/\\)\\]/' "
                          "deploy/quad5_runtime/run_quad.py | grep -oE 'results/policies/quad5_Q[0-9]+'"],
                         capture_output=True, text=True).stdout.split()
    assert out == [p for _, p in POLICY_BY_LATENCY], (out, "pi_setup.sh's extraction does not match the table")
    assert "awk '/^POLICY_BY_LATENCY" in open(sh).read()


def test_engage_on_override():
    """The hold goal is latched when the override switch is seen on, not at program start; no battery reading yet
    must not latch a 0 V fault; switching off and on again re-arms after a fault."""
    from ..run_quad import QuadRuntime
    from ..backends import SimBackend
    cfg = FcConfig()
    be = SimBackend(cfg, start=(0, 0, 0.05))
    be.override, be.vbat = False, 0.0
    rt = QuadRuntime("results/policies/quad5_Q003", be, cfg)
    assert "idle" in rt.tick()                               # on the ground, pilot has it, no vbat yet
    be.vbat = 23.5
    assert "idle" in rt.tick() and not rt.engaged
    be.d.qpos[:3] = (0.3, -0.2, 1.0)                         # pilot flies it up to 1 m, then flips override
    be.override = True
    out = rt.tick()
    assert rt.engaged and "fault" not in out and np.allclose(rt.goal, (0.3, -0.2, 1.0), atol=0.02)
    rt.safety.fault = "test fault"
    assert "fault" in rt.tick()
    be.override = False
    rt.tick()
    be.override = True
    assert "fault" not in rt.tick() and rt.engaged


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
