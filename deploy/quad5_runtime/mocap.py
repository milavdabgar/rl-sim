"""Pose input from the lab's fixed-camera mocap, over UDP.

Packet (little-endian, 40 bytes): f64 t_capture_s, 3 x f32 position m (lab frame: x forward, y left, z up),
4 x f32 quaternion wxyz (body -> lab), u32 frame id, u32 flags (bit 0 = tracking valid, bit 1 = only one camera saw
the tag, so expect cm-level error). The sender is deploy/lab_mocap/node.py.
Velocity comes from differencing positions with a short low-pass, as the policy was trained with velocity noise of
about 3 cm/s.
"""
import socket
import struct
import time

import numpy as np

FMT = "<d3f4fII"
SIZE = struct.calcsize(FMT)


def pack(t, pos, quat, frame, valid=True):
    return struct.pack(FMT, t, *pos, *quat, frame, 1 if valid else 0)


class MocapReceiver:
    def __init__(self, port=9870, vel_alpha=0.5):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.alpha = vel_alpha
        self.pos = self.quat = None
        self.vel = np.zeros(3)
        self.t = self.t_rx = None

    def poll(self):
        """Drain the socket; keep the newest valid sample. Returns True if a new sample arrived."""
        got = False
        while True:
            try:
                data = self.sock.recv(64)
            except BlockingIOError:
                return got
            if len(data) != SIZE:
                continue
            t, px, py, pz, qw, qx, qy, qz, _, flags = struct.unpack(FMT, data)
            if not flags & 1:
                continue
            self.update(t, np.array([px, py, pz]), np.array([qw, qx, qy, qz]))
            got = True

    def update(self, t, pos, quat):
        if self.pos is not None and t > self.t:
            v = (pos - self.pos) / (t - self.t)
            self.vel = self.alpha * v + (1 - self.alpha) * self.vel
        self.pos, self.quat, self.t, self.t_rx = pos, quat / np.linalg.norm(quat), t, time.monotonic()

    def age(self):
        return float("inf") if self.t_rx is None else time.monotonic() - self.t_rx
