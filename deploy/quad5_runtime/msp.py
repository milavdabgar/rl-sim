"""MultiWii Serial Protocol v1, the subset the runtime needs to talk to Betaflight over a UART (or TCP for SITL).

Frame: '$' 'M' <dir> <size:u8> <cmd:u8> <payload> <checksum = XOR of size, cmd and payload>
dir is '<' to the flight controller and '>' from it ('!' = error reply).
"""
import struct

MSP_STATUS = 101
MSP_RAW_IMU = 102
MSP_RC = 105
MSP_ATTITUDE = 108
MSP_ANALOG = 110
MSP_MOTOR_TELEMETRY = 139
MSP_SET_RAW_RC = 200


def encode(cmd, payload=b""):
    if len(payload) > 255:
        raise ValueError("MSP v1 payload is at most 255 bytes")
    body = bytes([len(payload), cmd]) + payload
    ck = 0
    for b in body:
        ck ^= b
    return b"$M<" + body + bytes([ck])


def set_raw_rc(channels_us):
    """MSP_SET_RAW_RC: channel values in microseconds, AETR1234 order (Betaflight's default map), 1000..2000."""
    vals = [int(min(2000, max(1000, round(c)))) for c in channels_us]
    return encode(MSP_SET_RAW_RC, struct.pack(f"<{len(vals)}H", *vals))


class Parser:
    """Incremental parser for replies; feed() bytes as they arrive, get (cmd, payload, ok) tuples back."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(b"$M")
            if i < 0:
                self.buf = self.buf[-1:] if self.buf.endswith(b"$") else bytearray()
                return out
            del self.buf[:i]
            if len(self.buf) < 6:
                return out
            direction, size, cmd = self.buf[2], self.buf[3], self.buf[4]
            if len(self.buf) < 6 + size:
                return out
            payload = bytes(self.buf[5:5 + size])
            ck = size ^ cmd
            for b in payload:
                ck ^= b
            good = ck == self.buf[5 + size] and direction in (ord(">"), ord("!"))
            out.append((cmd, payload, good and direction == ord(">")))
            del self.buf[:6 + size]


GYRO_LSB_PER_DPS = 16.4    # Betaflight's 2000 deg/s gyro scale (every IMU the 4.5 H7 targets use)


def decode_raw_imu(payload):
    """MSP_RAW_IMU: 9 x int16 (acc xyz, gyro xyz, mag xyz); returns the gyro in rad/s, Betaflight body axes.
    Despite its name, gyroRateDps() divides the already-scaled deg/s value by the gyro scale again, so the field is
    deg/s x 16.4 (checked on Betaflight 4.5 SITL by sitl_check.py: 2 rad/s read back as 1879)."""
    v = struct.unpack("<9h", payload[:18])
    return [x / GYRO_LSB_PER_DPS * 3.141592653589793 / 180 for x in v[3:6]]


def decode_rc(payload):
    """MSP_RC: the channel values Betaflight is using now, u16 us each: roll, pitch, yaw, throttle, AUX1, AUX2, ...
    (its internal order, not the radio's AETR; checked on SITL)."""
    return list(struct.unpack(f"<{len(payload) // 2}H", payload[:len(payload) // 2 * 2]))


def decode_analog(payload):
    """MSP_ANALOG: vbat in 0.1 V units as the first byte (newer firmware also appends a u16 in 0.01 V at offset 7)."""
    if len(payload) >= 9:
        return struct.unpack("<H", payload[7:9])[0] / 100.0
    return payload[0] / 10.0


def decode_motor_telemetry(payload):
    """MSP_MOTOR_TELEMETRY: u8 motor count, then 13 bytes per motor: u32 rpm (mechanical: bidirectional-DShot eRPM
    divided by motor_poles / 2), u16 invalid frames in 0.01 %, u8 ESC temperature C, u16 0.01 V, u16 0.01 A, u16 mAh.
    Returns (rpm list, invalid fraction list); invalid is 1.0 for a motor that has sent no telemetry."""
    n = payload[0]
    rpm, bad = [], []
    for i in range(n):
        r, b, _, _, _, _ = struct.unpack_from("<IHBHHH", payload, 1 + 13 * i)
        rpm.append(float(r))
        bad.append(b / 10000.0)
    return rpm, bad
