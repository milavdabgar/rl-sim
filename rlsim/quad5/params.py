"""Physical model of Darshan's 5" quad (planning/bom-india/build_bom_final.py) and the domain-randomization ranges.

Every nominal value here is an estimate until the thrust/latency stand measures it:
  - mass: ~100 g frame + 4 x 32 g T-Motor 2306.3 + ~15 g Kakute H7 + AIKON 4-in-1 + ~175 g 6S 1100 mAh + 11 g Pi Zero
    2 W + receiver, props and printed guards, about 0.60 kg;
  - inertia: typical for a 5" race frame of that mass;
  - thrust: a 2306 1700KV on 6S with 5x4.8x3 props makes about 1.4 kgf, so the frame could lift ~9x its weight.
    Commands are capped at 2.5x hover (also set as the Betaflight throttle limit) because this is a lab testbed;
  - the policy flies through Betaflight's acro mode: it sends collective thrust + body rates (CTBR) over MSP, and
    Betaflight's rate PID closes the inner loop. That loop is modelled as a first-order lag on the rates;
  - latency covers mocap capture + Wi-Fi/UART + MSP + ESC; the stand's bidirectional-DShot data will pin it down.
"""
from dataclasses import dataclass, field

G = 9.81
INT_LEAK = 0.995        # position-error integral input: leak per policy step (~4 s time constant), so it cannot wind up
INT_CLAMP = 0.5         # m*s


@dataclass
class QuadParams:
    mass: float = 0.60                      # kg
    inertia: tuple = (2.0e-3, 2.0e-3, 3.5e-3)   # kg m^2 (only used for the rate-disturbance scale)
    max_thrust_hover_ratio: float = 2.5     # command cap, x hover thrust
    max_rate: tuple = (6.0, 6.0, 3.0)       # rad/s roll, pitch, yaw command limits (Betaflight linear rates)
    rate_tau: float = 0.030                 # s, closed-loop Betaflight rate response
    motor_tau: float = 0.030                # s, thrust response
    drag: tuple = (0.25, 0.25, 0.35)        # N/(m/s), linear body drag, world axes
    latency: float = 0.025                  # s, action -> effect
    obs_latency_steps: int = 0              # extra policy-step delay on observations (mocap)

    @property
    def hover_thrust(self):
        return self.mass * G


@dataclass
class DRRanges:
    """Each field is (low, high) as a multiplier of the nominal value, unless noted."""
    mass: tuple = (0.85, 1.15)
    thrust_scale: tuple = (0.80, 1.20)      # battery sag + throttle->thrust map error (the policy does not know it)
    rate_tau: tuple = (0.6, 2.0)
    motor_tau: tuple = (0.5, 1.7)
    drag: tuple = (0.5, 1.5)
    latency_s: tuple = (0.010, 0.050)       # absolute seconds
    obs_delay_prob: float = 0.5             # chance the observation is one policy step (20 ms) old
    wind_n: float = 0.6                     # constant wind force, N per axis (uniform +-)
    rate_dist: float = 0.6                  # rad/s^2 random-walk scale of unmodelled rate disturbance
    kick_mps: float = 0.6                   # random velocity kick (gust/bump), m/s per axis
    kick_every_s: tuple = (2.0, 5.0)
    obs_noise: dict = field(default_factory=lambda: {"pos": 0.005, "vel": 0.03, "grav": 0.01, "rate": 0.05})
