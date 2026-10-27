"""Fault checks for the quad runtime. Any fault latches: the runtime stops sending policy commands and descends
(throttle ramps to just under hover, rates zero) until the pilot flips the MSP-override switch off or disarms.
The radio stays the master: Betaflight only listens to MSP while the override switch is on.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Limits:
    box_min: tuple = (-1.8, -1.8, 0.0)       # lab frame, m; must sit inside the net
    box_max: tuple = (1.8, 1.8, 2.0)
    max_tilt_deg: float = 60.0
    mocap_timeout_s: float = 0.10
    min_vbat: float = 19.8                   # 6S at 3.3 V/cell under load
    max_speed: float = 3.0


class Safety:
    def __init__(self, limits: Limits | None = None):
        self.lim, self.fault = limits or Limits(), None

    def check(self, pos, vel, quat, mocap_age, vbat):
        if self.fault:
            return self.fault
        lim = self.lim
        w, x, y, z = quat
        up_z = 1 - 2 * (x * x + y * y)
        if mocap_age > lim.mocap_timeout_s:
            self.fault = f"mocap stale for {mocap_age * 1000:.0f} ms"
        elif np.any(np.asarray(pos) < lim.box_min) or np.any(np.asarray(pos) > lim.box_max):
            self.fault = f"outside geofence at {np.round(pos, 2).tolist()}"
        elif up_z < np.cos(np.radians(lim.max_tilt_deg)):
            self.fault = f"tilt above {lim.max_tilt_deg} deg"
        elif np.linalg.norm(vel) > lim.max_speed:
            self.fault = f"speed {np.linalg.norm(vel):.1f} m/s"
        elif vbat < lim.min_vbat:
            self.fault = f"battery {vbat:.1f} V"
        return self.fault
