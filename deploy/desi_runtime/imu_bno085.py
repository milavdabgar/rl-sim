"""BNO085 over I2C on the Raspberry Pi 5 (Adafruit CircuitPython driver: pip install adafruit-circuitpython-bno08x).

read() -> (quat_wxyz in the IMU's world frame, gyro [rad/s] in the IMU frame). The game rotation vector (gyro +
accelerometer, no magnetometer) is used: the policy only needs the gravity direction and body rates, and motors near
the IMU would bend a magnetometer heading anyway. Untested on hardware so far.
"""
import numpy as np


class Bno085:
    def __init__(self, address: int = 0x4A):
        import board
        import busio
        from adafruit_bno08x import BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE
        from adafruit_bno08x.i2c import BNO08X_I2C
        self.dev = BNO08X_I2C(busio.I2C(board.SCL, board.SDA, frequency=400_000), address=address)
        self.dev.enable_feature(BNO_REPORT_GAME_ROTATION_VECTOR)
        self.dev.enable_feature(BNO_REPORT_GYROSCOPE)

    def read(self):
        i, j, k, r = self.dev.game_quaternion          # driver order: (i, j, k, real)
        return np.array([r, i, j, k]), np.array(self.dev.gyro)
