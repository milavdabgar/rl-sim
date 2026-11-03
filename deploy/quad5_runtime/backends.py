"""Where the runtime gets state from and sends RC channels to.

  SimBackend      closed-loop test without hardware: the channels are decoded exactly as Betaflight would (stick ->
                  rate, throttle -> thrust via the same thrust curve) and drive the MuJoCo per-motor + rate-PID plant
                  from rlsim/quad5/sim2sim_mujoco.py. Mocap and gyro are produced with latency like the real ones.
  HardwareBackend MocapReceiver (UDP) + Betaflight over a UART (or TCP for Betaflight SITL) using MSP.
"""
import math
import time

import mujoco
import numpy as np

from rlsim.quad5.obs_np import quat_to_R
from rlsim.quad5.params import G, QuadParams
from rlsim.quad5.sim2sim_mujoco import MIX, MOTOR_MAX_N, UNMIX, XML, RatePID

from . import msp
from .mapping import FcConfig, gyro_to_flu
from .mocap import MocapReceiver


class SimBackend:
    realtime = False
    override = True     # no radio: the policy has control from the first tick

    def __init__(self, cfg: FcConfig, params: QuadParams | None = None, start=(0, 0, 1.0), latency_s=0.03,
                 vbat=23.5, thrust_scale=1.0, seed=0):
        self.cfg, self.p = cfg, params or QuadParams()
        self.m = mujoco.MjModel.from_xml_string(XML.format(mass=self.p.mass, ixx=self.p.inertia[0],
                                                           iyy=self.p.inertia[1], izz=self.p.inertia[2]))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:3] = start
        self.pid = RatePID(self.p.inertia)
        self.thrusts = np.full(4, self.p.mass * G / 4)
        self.vbat, self.thrust_scale = vbat, thrust_scale
        hover_us = np.interp(self.p.hover_thrust / (vbat / cfg.v_ref) ** 2, cfg.thrust_n, cfg.throttle_us)
        self.queue = [(1500.0, 1500.0, hover_us, 1500.0)] * int(round(latency_s / self.m.opt.timestep) + 1)
        self.t = 0.0
        self.rng = np.random.default_rng(seed)

    def read(self):
        """(pos, vel, quat, mocap_age_s, gyro_flu, vbat) with mocap-like noise."""
        d = self.d
        pos = d.qpos[:3] + self.rng.normal(0, 0.003, 3)
        vel = d.qvel[:3] + self.rng.normal(0, 0.02, 3)
        return pos, vel, d.qpos[3:7].copy(), 0.01, d.qvel[3:6] + self.rng.normal(0, 0.02, 3), self.vbat

    def send(self, channels):
        self.queue.append(tuple(channels[:4]))

    def advance(self, dt):
        cfg, d, m = self.cfg, self.d, self.m
        for _ in range(int(round(dt / m.opt.timestep))):
            roll, pitch, thr, yaw = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
            # Betaflight side: sticks -> rate setpoints (linear ACTUAL rates), throttle -> motor output
            sp = (np.array([roll, pitch, yaw]) - 1500) / 500 * np.asarray(cfg.max_rate_rad_s) * np.asarray(cfg.stick_sign)
            thrust = np.interp(thr, cfg.throttle_us, cfg.thrust_n) * (self.vbat / cfg.v_ref) ** 2 * self.thrust_scale
            tau = self.pid(sp, d.qvel[3:6].copy(), m.opt.timestep)
            target = np.clip(UNMIX @ np.concatenate([[thrust], tau]), 0.0, MOTOR_MAX_N)
            self.thrusts += m.opt.timestep * (target - self.thrusts) / 0.03
            F, tx, ty, tz = MIX @ self.thrusts
            R = quat_to_R(d.qpos[3:7])
            d.xfrc_applied[1, :3] = R @ np.array([0, 0, F]) - np.array(self.p.drag) * d.qvel[:3]
            d.xfrc_applied[1, 3:] = R @ np.array([tx, ty, tz])
            mujoco.mj_step(m, d)
        self.t += dt


OVERRIDE_CH = 5    # AUX2, the MSP OVERRIDE switch (betaflight_cli.txt: aux 1 50 1 1700 2100)


class HardwareBackend:
    """Betaflight over serial (pyserial) or TCP (SITL: 'tcp://127.0.0.1:5761'), mocap over UDP."""
    realtime = True

    def __init__(self, cfg: FcConfig, port="/dev/serial0", baud=921600, mocap_port=9870):
        self.cfg = cfg
        if port.startswith("tcp://"):
            import socket
            host, p = port[6:].split(":")
            self.io = socket.create_connection((host, int(p)))
            self.io.setblocking(False)
            self._read = lambda: self._sock_read()
            self._write = self.io.sendall
        else:
            import serial
            self.io = serial.Serial(port, baud, timeout=0)
            self._read = lambda: self.io.read(512)
            self._write = self.io.write
        self.parser = msp.Parser()
        self.mocap = MocapReceiver(mocap_port)
        self.gyro_flu, self.vbat = np.zeros(3), 0.0       # vbat 0 = no MSP_ANALOG reply yet
        self.override = False                             # AUX2 (MSP OVERRIDE) as Betaflight reports it

    def _sock_read(self):
        try:
            return self.io.recv(512)
        except BlockingIOError:
            return b""

    def read(self):
        self.mocap.poll()
        self._write(msp.encode(msp.MSP_RAW_IMU) + msp.encode(msp.MSP_ANALOG) + msp.encode(msp.MSP_RC))  # replies by next tick
        for cmd, payload, ok in self.parser.feed(self._read()):
            if ok and cmd == msp.MSP_RAW_IMU:
                self.gyro_flu = gyro_to_flu(msp.decode_raw_imu(payload), self.cfg)
            elif ok and cmd == msp.MSP_ANALOG:
                self.vbat = msp.decode_analog(payload)
            elif ok and cmd == msp.MSP_RC:
                rc = msp.decode_rc(payload)
                self.override = len(rc) > OVERRIDE_CH and rc[OVERRIDE_CH] > 1700
        mc = self.mocap
        if mc.pos is None:
            return None
        return mc.pos, mc.vel, mc.quat, mc.age(), self.gyro_flu, self.vbat

    def send(self, channels):
        self._write(msp.set_raw_rc(channels))

    def advance(self, dt):
        time.sleep(max(0.0, dt))
