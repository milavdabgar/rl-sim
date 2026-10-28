"""Policy action -> Betaflight RC channels, and Betaflight gyro -> the policy's body frame.

Betaflight must be set up to match (see README): acro (no angle mode); rates type ACTUAL with center sensitivity =
max rate and expo 0, so stick deflection maps linearly to rate; max rates 340 deg/s roll/pitch and 170 deg/s yaw
(the policy's 6 / 6 / 3 rad/s rounded to Betaflight's 10 deg/s steps); throttle limit so 2000 us is no more than the policy's 2.5x hover cap; MSP override
enabled for channels 1-4 and assigned to a radio switch, so the pilot takes over by flipping it.

Axes: the policy uses body FLU (x forward, y left, z up; positive roll = right side down, positive pitch = nose down,
positive yaw = nose left). Betaflight sticks: roll right, pitch nose down (stick forward), yaw nose right.
The sign tables below encode that; sitl_check.py verifies them closed loop against Betaflight 4.5 SITL. Betaflight
negates yaw stick input (rc.c) but its gyro axes are FLU, so only the yaw stick sign is -1. Still check on the bench
(props off) that the configurator's 3D model follows the real board, i.e. board alignment is right.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FcConfig:
    # Betaflight's configured max rates. ACTUAL rates take 10 deg/s steps, so the policy's 6 / 6 / 3 rad/s
    # (344 / 172 deg/s) becomes 340 / 170 deg/s; full-stick policy commands clip by 1%.
    max_rate_rad_s: tuple = tuple(np.radians([340.0, 340.0, 170.0]))
    stick_sign: tuple = (1, 1, -1)              # policy FLU rate -> Betaflight stick direction (roll, pitch, yaw)
    gyro_sign: tuple = (1, 1, 1)                # Betaflight's internal gyro axes are already FLU (SITL-checked)
    # thrust map from the thrust stand: total thrust (N) at each throttle (us) at v_ref; scaled by (V/v_ref)^2.
    # Placeholder until measured (FcConfig.from_stand): thrust ~ 56 N * ((us - 1000)/1000)^2 (4 x 14 N at full throttle).
    throttle_us: list = field(default_factory=lambda: list(np.linspace(1000, 2000, 11)))
    thrust_n: list = field(default_factory=lambda: list(56.0 * np.linspace(0, 1, 11) ** 2))
    v_ref: float = 24.0                         # 6S, measured under load on the stand
    idle_us: int = 1050                         # never command below airmode idle while flying
    aux: tuple = (1000, 1000, 1000, 1000)      # AUX1..4 passed through (arming/override come from the radio)

    @classmethod
    def from_stand(cls, path):
        """Thrust curve measured by the stand (deploy/quad5_stand/fit_stand.py -> stand_fit.json)."""
        import json
        fit = json.load(open(path))
        return cls(throttle_us=fit["throttle_us"], thrust_n=fit["thrust_n"], v_ref=fit["v_ref"])


def rates_to_sticks(rates_flu, cfg: FcConfig):
    r = np.asarray(rates_flu) * np.asarray(cfg.stick_sign) / np.asarray(cfg.max_rate_rad_s)
    return 1500 + 500 * np.clip(r, -1, 1)


def thrust_to_throttle(thrust_n, vbat, cfg: FcConfig):
    """Invert the measured thrust curve, compensating battery sag with the (V/v_ref)^2 law."""
    scale = (max(vbat, 1.0) / cfg.v_ref) ** 2
    us = np.interp(thrust_n / scale, cfg.thrust_n, cfg.throttle_us)
    return float(np.clip(us, cfg.idle_us, 2000))


def action_to_channels(action, hover_thrust_n, cap_ratio, vbat, cfg: FcConfig):
    """Policy action in [-1, 1]^4 -> (AETR + AUX channel list in us, commanded thrust N, commanded rates rad/s)."""
    a = np.clip(np.asarray(action, np.float64), -1, 1)
    thrust = float(np.clip(hover_thrust_n * (1 + 1.5 * a[0]), 0, cap_ratio * hover_thrust_n))
    rates = a[1:] * np.asarray(cfg.max_rate_rad_s)
    roll, pitch, yaw = rates_to_sticks(rates, cfg)
    thr = thrust_to_throttle(thrust, vbat, cfg)
    return [roll, pitch, thr, yaw, *cfg.aux], thrust, rates


def gyro_to_flu(gyro_bf, cfg: FcConfig):
    return np.asarray(gyro_bf) * np.asarray(cfg.gyro_sign)
