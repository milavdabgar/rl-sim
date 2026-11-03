"""Check the runtime's stick and gyro conventions against real Betaflight code (SITL) before any flight.

Betaflight SITL (4.5-maintenance, `make TARGET=SITL`) is the flight controller. This script is its physics: a
rate-only rigid body with Betaflight's QUADX motor layout (M1 rear-right, M2 front-right, M3 rear-left,
M4 front-left; yaw_motors_reversed = OFF, where Betaflight's mixer speeds up M2 and M3 to yaw nose-left, so those
are the clockwise props seen from above; the other spin pattern makes the yaw loop diverge). It reads
SITL's raw motor outputs (UDP 9001) and sends back the body rates in SITL's fdm packet (UDP 9003, FRD body frame,
as the ArduPilot Gazebo plugin does). SITL's UDP RC input (9004) is the radio: AUX1 arms and AUX2 turns MSP override
on, as on the real quad. The runtime side uses this package's own msp + mapping code over TCP 5761.

Checks:
  gyro    spin the body at known FLU rates; MSP_RAW_IMU through decode_raw_imu + gyro_to_flu must return them
  sticks  command FLU rates through rates_to_sticks over MSP override; Betaflight's own rate loop (which uses its
          internal gyro, not ours) must settle the body at those rates, so only the stick map is under test

  ~/code/betaflight-sitl/obj/main/betaflight_SITL.elf must exist (see README: "Betaflight SITL check").
  venv/bin/python -m deploy.quad5_runtime.sitl_check [--sitl PATH]
"""
import argparse
import os
import socket
import struct
import subprocess
import time

import numpy as np

from rlsim.quad5.params import QuadParams
from rlsim.quad5.sim2sim_mujoco import ARM, MOTOR_MAX_N, YAW_K

from . import msp
from .mapping import FcConfig, gyro_to_flu, rates_to_sticks

MSP_STATUS_EX = 150
ARMING_FLAGS = ["NO_GYRO", "FAILSAFE", "RX_FAILSAFE", "NOT_DISARMED", "BOXFAILSAFE", "RUNAWAY_TAKEOFF", "CRASH",
                "THROTTLE", "ANGLE", "BOOT_GRACE_TIME", "NOPREARM", "LOAD", "CALIBRATING", "CLI", "CMS_MENU", "BST",
                "MSP", "PARALYZE", "GPS", "RESC", "DSHOT_TELEM", "REBOOT_REQUIRED", "DSHOT_BITBANG",
                "ACC_CALIBRATION", "MOTOR_PROTOCOL", "ARM_SWITCH"]
SITL = os.path.expanduser("~/code/betaflight-sitl/obj/main/betaflight_SITL.elf")
FDM_FMT = "<d3d3d4d3d3dd"          # fdm_packet: t, gyro rpy, accel xyz, quat wxyz, vel, pos, pressure
RC_FMT = "<d16H"                    # rc_packet: t, 16 channels
RAW_FMT = "<H2x16f"                 # servo_packet_raw: motor count, then pwm per output (1000..2000)
# Betaflight QUADX in FLU (x forward, y left); SPIN +1 = clockwise from above, which reacts with +z torque
POS = np.array([[-ARM, -ARM], [ARM, -ARM], [-ARM, ARM], [ARM, ARM]])
SPIN = np.array([1, -1, -1, 1])
DAMP = np.array([2e-3, 2e-3, 1e-2])   # N m per rad/s: rotor/airframe damping; without it Betaflight's yaw loop limit-cycles

CLI_SETUP = [
    "set motor_pwm_protocol = PWM", "set small_angle = 180", "set rates_type = ACTUAL",
    "set roll_rc_rate = 34", "set roll_srate = 34", "set pitch_rc_rate = 34", "set pitch_srate = 34",
    "set yaw_rc_rate = 17", "set yaw_srate = 17", "set roll_expo = 0", "set pitch_expo = 0", "set yaw_expo = 0",
    "aux 0 0 0 1700 2100 0 0",       # ARM on AUX1 high
    "aux 1 50 1 1700 2100 0 0",      # MSP OVERRIDE (permanent id 50) on AUX2 high
    "set msp_override_channels_mask = 15",
]


class Sitl:
    def __init__(self, path, workdir):
        self.path, self.workdir, self.proc = path, workdir, None

    def start(self):
        os.makedirs(self.workdir, exist_ok=True)
        log = open(os.path.join(self.workdir, "sitl.log"), "a")
        self.proc = subprocess.Popen([self.path], cwd=self.workdir, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(50):
            try:
                return socket.create_connection(("127.0.0.1", 5761), timeout=0.2)
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("SITL did not open tcp://127.0.0.1:5761")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(5)


def cli(sock, lines):
    """Run CLI commands and save (SITL exits on the reboot that follows)."""
    sock.settimeout(0.3)
    for line in ["#", *lines, "save"]:
        sock.sendall(line.encode() + b"\r\n")
        time.sleep(0.15)
        try:
            while sock.recv(65536):
                pass
        except (socket.timeout, OSError):
            pass
    sock.close()


class Plant:
    """Rate-only rigid body (FLU body rates) driven by Betaflight's motor outputs."""

    def __init__(self, p: QuadParams):
        self.J = np.array(p.inertia)
        self.w = np.zeros(3)
        self.thrust = np.zeros(4)
        self.hold = None            # forced body rates for the gyro check

    def step(self, pwm, dt):
        u = np.clip((np.asarray(pwm) - 1000) / 1000, 0, 1)
        self.thrust += dt * (MOTOR_MAX_N * u ** 2 - self.thrust) / 0.03
        tau = np.array([POS[:, 1] @ self.thrust, -POS[:, 0] @ self.thrust, YAW_K * SPIN @ self.thrust]) - DAMP * self.w
        self.w = self.hold.copy() if self.hold is not None else self.w + dt * (tau - np.cross(self.w, self.J * self.w)) / self.J


class Rig:
    def __init__(self, cfg: FcConfig):
        self.cfg = cfg
        self.plant = Plant(QuadParams())
        self.fdm = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rc = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.motors = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.motors.bind(("127.0.0.1", 9001))
        self.motors.setblocking(False)
        self.pwm = np.full(4, 1000.0)
        self.parser = msp.Parser()
        self.gyro_msp = None
        self.arming_flags = None
        self.rc_now = None              # MSP_RC: what Betaflight is using (the runtime reads AUX2 from it)
        self.t0 = time.monotonic()

    def connect(self, sock):
        self.tcp = sock                 # SITL has one client slot per UART; closing any client closes the UART
        self.tcp.setblocking(False)

    def run(self, seconds, aux, sticks=None, rate_hz=1000):
        """Advance in real time; aux = (arm, override) booleans; sticks = (roll, pitch, thr, yaw) us over MSP."""
        dt, k = 1.0 / rate_hz, 0
        t_next = time.monotonic()
        t_end = t_next + seconds
        while time.monotonic() < t_end:
            try:
                while True:
                    n, *raw = struct.unpack(RAW_FMT, self.motors.recv(256))
                    if n >= 4:
                        self.pwm = np.array(raw[:4])
            except BlockingIOError:
                pass
            self.plant.step(self.pwm, dt)
            w = self.plant.w
            t = time.monotonic() - self.t0
            self.fdm.sendto(struct.pack(FDM_FMT, t, w[0], -w[1], -w[2], 0, 0, -9.80665, 1, 0, 0, 0,
                                        0, 0, 0, 0, 0, 0, 101325.0), ("127.0.0.1", 9003))
            if k % 20 == 0:                                   # 50 Hz radio and MSP, like the runtime
                ch = [1500, 1500, 1000, 1500, 2000 if aux[0] else 1000, 2000 if aux[1] else 1000] + [1500] * 10
                self.rc.sendto(struct.pack(RC_FMT, t, *ch), ("127.0.0.1", 9004))
                out = msp.encode(msp.MSP_RAW_IMU) + msp.encode(MSP_STATUS_EX) + msp.encode(msp.MSP_RC)
                if sticks is not None:
                    out = msp.set_raw_rc(list(sticks) + [1000] * 4) + out
                self.tcp.sendall(out)
                try:
                    for cmd, payload, ok in self.parser.feed(self.tcp.recv(4096)):
                        if ok and cmd == msp.MSP_RAW_IMU:
                            self.gyro_msp = gyro_to_flu(msp.decode_raw_imu(payload), self.cfg)
                        elif ok and cmd == msp.MSP_RC:
                            self.rc_now = msp.decode_rc(payload)
                        elif ok and cmd == MSP_STATUS_EX:
                            i = 16 + payload[15]                # skip the extra flight-mode bytes
                            bits = struct.unpack("<I", payload[i + 1:i + 5])[0]
                            self.arming_flags = [f for b, f in enumerate(ARMING_FLAGS) if bits >> b & 1]
                except BlockingIOError:
                    pass
            k += 1
            t_next += dt
            time.sleep(max(0.0, t_next - time.monotonic()))
        return self.plant.w.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sitl", default=SITL)
    ap.add_argument("--workdir", default=os.path.expanduser("~/code/betaflight-sitl/run"))
    a = ap.parse_args()
    cfg = FcConfig()
    sitl = Sitl(a.sitl, a.workdir)
    cli(sitl.start(), CLI_SETUP)
    sitl.proc.wait(10)
    rig = Rig(cfg)
    rig.connect(sitl.start())
    fails = []
    try:
        print("stick check (arm, MSP override on, command FLU rates; Betaflight's rate loop must settle there):")
        for i in range(60):                                   # boot grace time + sensor calibration (body still)
            rig.run(0.5, aux=(False, False))
            if rig.arming_flags == []:
                break
        print(f"  ready to arm after {0.5 * (i + 1):.1f} s (flags {rig.arming_flags})")
        rig.run(1.0, aux=(True, False))                       # arm with the radio's throttle low
        if rig.arming_flags:
            print(f"  did not arm: {rig.arming_flags}")
        from .backends import OVERRIDE_CH
        rig.run(0.3, aux=(True, False), sticks=(1600, 1400, 1300, 1550))
        off = rig.rc_now
        rig.run(0.3, aux=(True, True), sticks=(1600, 1400, 1300, 1550))
        on = rig.rc_now
        # MSP_RC lists roll, pitch, yaw, throttle, AUX1, AUX2...; the runtime only needs AUX2 from it
        ok = off[OVERRIDE_CH] < 1700 < on[OVERRIDE_CH]
        print(f"  override readback (MSP_RC): switch off {off[:6]}, on {on[:6]} -> {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append("override readback")
        hover_ch = 1500
        for axis, name in enumerate(["roll", "pitch", "yaw"]):
            target = np.zeros(3)
            target[axis] = 1.0
            roll, pitch, yaw = rates_to_sticks(target, cfg)
            rig.plant.w[:] = 0
            rig.run(1.2, aux=(True, True), sticks=(roll, pitch, hover_ch, yaw))
            w = np.mean([rig.run(0.05, aux=(True, True), sticks=(roll, pitch, hover_ch, yaw)) for _ in range(10)], 0)
            ok = np.allclose(w, target, atol=0.25)
            print(f"  {name:5s} command {target.tolist()} rad/s -> settles at {w.round(2).tolist()}  "
                  f"{'OK' if ok else 'MISMATCH'}   (motors {rig.pwm.round().tolist()})")
            fails += [] if ok else [f"stick {name}"]
        rig.run(0.5, aux=(False, False))                      # disarm before the gyro check
        rig.plant.w[:] = 0
        print("gyro check (body held at a known FLU rate, read back through MSP_RAW_IMU + gyro_to_flu):")
        for axis, name in enumerate(["roll", "pitch", "yaw"]):
            w = np.zeros(3)
            w[axis] = 2.0
            rig.plant.hold = w
            rig.run(0.6, aux=(False, False))
            got = rig.gyro_msp
            ok = got is not None and np.allclose(got, w, atol=0.1)
            print(f"  {name:5s} true {w.round(2).tolist()} rad/s, runtime reads {np.round(got, 2).tolist()}  "
                  f"{'OK' if ok else 'MISMATCH'}")
            fails += [] if ok else [f"gyro {name}"]
        rig.plant.hold = None
        rig.plant.w[:] = 0

    finally:
        rig.tcp.close()
        sitl.stop()
    print("ALL OK" if not fails else f"FAILED: {', '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
