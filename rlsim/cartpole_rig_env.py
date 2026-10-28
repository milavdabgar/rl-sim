"""Sim twin of the planned cart-pole rig (Stage 2 testbed): a belt-driven cart on an MGN12 rail, a free pole on a
608 bearing read by an AS5600, NEMA17 + TMC2209 on a 20T GT2 pulley, limit switches at both ends.

The stepper is modelled as the rotary pendulum's is: a near-rigid position source, not a force source. The action
is a commanded cart ACCELERATION, integrated every 1 ms physics step (as FastAccelStepper ramps the step rate) to a
velocity (capped) and a position target that a stiff slide actuator follows. The firmware's soft limit is part of
the plant: when the cart's stopping distance at the maximum deceleration reaches the soft limit, the firmware brakes
at that deceleration regardless of the command, so the cart never reaches the switches in normal running. The
same rule goes into the firmware (`soft_limit_accel`). A switch hit is a fault there (motor off); here the cart
stops dead on the joint limit and the episode ends with a penalty (terminate=True only on that fault: the soft
limit keeps it unreachable, so this does not create the rotary pendulum's crash-into-the-stop optimum).

Travel comes from the BOM, and the belt is the binding limit (computed in `track_geometry`):
  closed GT2 loop 610 mm on two 20T pulleys (pitch diameter 12.73 mm) -> pulley centres 285 mm apart; minus a 50 mm
  cart and 15 mm clearance to each pulley housing -> 205 mm of travel, +-102 mm, switches 5 mm inside, soft limit
  15 mm inside the switches (+-82 mm).
  The 400 mm rail alone would allow 335 mm (minus the 45 mm MGN12H block and 10 mm end clamps), +-168 mm, which
  needs an open GT2 belt of about 0.8 m. track="rail" models that.

Pole (design values until the CAD exists): 6 mm aluminium rod, 300 mm, 25 g with the magnet hub, COM at 150 mm.
Its upright instability rate sqrt(m g l / (I + m l^2)) = 7.0 rad/s, slower than the rotary pendulum's 12.5 rad/s.
Pole bearing friction: the rotary pendulum's sysid values (same 608 bearing).

Drive limits: 20T GT2 = 40 mm per motor turn. At 1/8 microstepping (1600 steps/rev, 0.025 mm per step) the AVR's
~50 kHz FastAccelStepper ceiling is 1.25 m/s; NEMA17 torque at 12 V falls off past ~1000 rpm (0.67 m/s), so the cap
is 0.8 m/s. 15 m/s^2 needs about 4.3 N on (cart 0.13 kg + rotor 0.13 kg reflected + pole), 0.03 N m at the shaft,
far below the 0.42 N m holding torque. Both are domain-randomized, along with the pole, friction, latency and noise.

Observation (5 + act_hist): [x / x_soft, sin(theta), cos(theta), xdot, thetadot, last actions...], theta = 0 upright,
x and xdot as the firmware reports them (step count and commanded velocity), theta from the AS5600 (12 bit) with
noise. Without the action history the policy cannot tell what is still in flight, and fails at 40 ms (CP001).
"""

import math
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.spaces import Box

GRAVITY = 9.81

GT2_PITCH_M = 0.002
PULLEY_TEETH = 20
PULLEY_PITCH_D_M = PULLEY_TEETH * GT2_PITCH_M / math.pi                # 12.73 mm
BELT_LOOP_M = 0.610
RAIL_M = 0.400
MGN12H_BLOCK_M = 0.0454
RAIL_END_CLAMP_M = 0.010
CART_LEN_M = 0.050
PULLEY_CLEARANCE_M = 0.015
SWITCH_INSET_M = 0.005                                                 # switch trips this far inside the travel end
SOFT_INSET_M = 0.015                                                   # firmware soft limit, inside the switches

CART_MASS_KG = 0.13
POLE_MASS_KG = 0.025
POLE_LEN_M = 0.30
POLE_COM_M = 0.15
POLE_I_COM = POLE_MASS_KG * POLE_LEN_M ** 2 / 12
POLE_VISCOUS = 9.899e-06                                               # rotary pendulum sysid (608 bearing)
POLE_COULOMB = 1.846e-05

MAX_ACCEL = 15.0                                                       # m/s^2
MAX_VEL = 0.8                                                          # m/s

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
PHYS_DT = 0.001
SUBSTEPS = round(CONTROL_DT / PHYS_DT)
EPISODE_S = 10.0
MAX_STEPS = round(EPISODE_S * CONTROL_HZ)
AS5600_LSB = 2 * math.pi / 4096

K_THETA_DOT = 0.001                                                    # the rotary pendulum's quadratic cost
K_X = 0.5
K_XDOT = 0.05
K_ACTION = 0.20
SWITCH_PENALTY = 200.0


def track_geometry(track="bom610"):
    """Half travel, switch position and soft limit (m, from the centre)."""
    centres = (BELT_LOOP_M - math.pi * PULLEY_PITCH_D_M) / 2
    belt = centres - CART_LEN_M - 2 * PULLEY_CLEARANCE_M
    rail = RAIL_M - MGN12H_BLOCK_M - 2 * RAIL_END_CLAMP_M
    travel = {"bom610": min(belt, rail), "rail": rail}[track]
    half = travel / 2
    return half, half - SWITCH_INSET_M, half - SWITCH_INSET_M - SOFT_INSET_M


def soft_limit_accel(pos, vel, accel, x_soft, a_max):
    """Firmware rule (also in the Nano firmware): brake at a_max once the stopping distance reaches the soft limit,
    and refuse to push outward when resting on it. Returns (accel, braking)."""
    if vel == 0.0:
        return (0.0, False) if abs(pos) >= x_soft and accel * pos > 0 else (accel, False)
    s = math.copysign(1.0, vel)
    if vel * vel / (2 * a_max) >= x_soft - s * pos:
        return -s * a_max, True
    return accel, False


@dataclass
class CartPoleDR:
    """Per-episode randomization (multipliers on the nominal unless noted)."""
    pole_mass: tuple = (0.8, 1.2)
    pole_com: tuple = (0.9, 1.1)
    pole_friction: tuple = (0.5, 2.0)
    max_accel: tuple = (0.8, 1.1)
    max_vel: tuple = (0.85, 1.05)
    latency_s: tuple = (0.0, 0.04)                                     # command -> motor, absolute
    theta_noise: tuple = (0.0, 0.004)                                  # rad, absolute
    thetadot_noise: tuple = (0.05, 0.25)                               # rad/s, absolute
    theta_bias: tuple = (-0.02, 0.02)                                  # rad, AS5600 zero error, absolute


NOMINAL = CartPoleDR(pole_mass=(1, 1), pole_com=(1, 1), pole_friction=(1, 1), max_accel=(1, 1), max_vel=(1, 1),
                     latency_s=(0.02, 0.02), theta_noise=(0.002, 0.002), thetadot_noise=(0.1, 0.1),
                     theta_bias=(0, 0))


def build_mjcf(half, pole_mass=POLE_MASS_KG, pole_com=POLE_COM_M, viscous=POLE_VISCOUS, coulomb=POLE_COULOMB):
    pole_len = 2 * pole_com
    i_com = pole_mass * pole_len ** 2 / 12
    m_drive = CART_MASS_KG + pole_mass + 5.4e-6 / (PULLEY_PITCH_D_M / 2) ** 2   # rotor inertia reflected to the belt
    kp = m_drive * 500.0 ** 2                                           # 500 rad/s position loop: near-rigid
    kv = 2 * math.sqrt(kp * m_drive)
    return f"""<mujoco model="cartpole_rig">
  <option timestep="{PHYS_DT}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom type="box" size="{half + 0.03} 0.006 0.004" pos="0 0 -0.01" rgba="0.5 0.5 0.5 1"/>
    <body name="cart">
      <joint name="slide" type="slide" axis="1 0 0" range="{-half} {half}" limited="true" armature="{m_drive - CART_MASS_KG - pole_mass}"/>
      <inertial pos="0 0 0" mass="{CART_MASS_KG}" diaginertia="1e-4 1e-4 1e-4"/>
      <geom type="box" size="{CART_LEN_M / 2} 0.02 0.01" rgba="0.3 0.5 0.8 1"/>
      <body name="pole" pos="0 0.025 0">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="{viscous}" frictionloss="{coulomb}"/>
        <inertial pos="0 0 -{pole_com}" mass="{pole_mass}" diaginertia="{i_com} {i_com} 1e-7"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{pole_len}" size="0.003" rgba="0.8 0.4 0.3 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="drive" joint="slide" kp="{kp}" kv="{kv}" ctrlrange="{-half} {half}"/>
  </actuator>
</mujoco>"""


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class CartPoleRigEnv(gym.Env):
    """Swing-up + balance from hanging. Action (1): cart acceleration in [-1, 1] x max_accel."""

    metadata = {"render_modes": [], "render_fps": CONTROL_HZ}

    def __init__(self, track="bom610", dr: CartPoleDR | None = None, upright_reset_frac=0.0, episode_steps=MAX_STEPS,
                 act_hist=0):
        self.half, self.x_switch, self.x_soft = track_geometry(track)
        self.dr = dr or CartPoleDR()
        self.upright_reset_frac = upright_reset_frac
        self.max_steps = episode_steps
        self.action_space = Box(-1.0, 1.0, (1,), np.float32)
        self.act_hist = act_hist                                       # last N actions appended (latency compensation)
        self.observation_space = Box(-np.inf, np.inf, (5 + act_hist,), np.float64)
        self._built = None

    def _sample(self, rng):
        u = lambda r: rng.uniform(*r)
        d = self.dr
        self.p = dict(pole_mass=POLE_MASS_KG * u(d.pole_mass), pole_com=POLE_COM_M * u(d.pole_com),
                      friction=u(d.pole_friction), a_max=MAX_ACCEL * u(d.max_accel), v_max=MAX_VEL * u(d.max_vel),
                      delay=round(u(d.latency_s) / PHYS_DT), th_noise=u(d.theta_noise), thd_noise=u(d.thetadot_noise),
                      th_bias=u(d.theta_bias))
        key = (round(self.p["pole_mass"], 4), round(self.p["pole_com"], 4), round(self.p["friction"], 2))
        if key != self._built:                                         # rebuilding costs ~1 ms; cache the last
            self.model = mujoco.MjModel.from_xml_string(build_mjcf(
                self.half, key[0], key[1], POLE_VISCOUS * key[2], POLE_COULOMB * key[2]))
            self.data = mujoco.MjData(self.model)
            self._built = key

    def _obs(self):
        rng = self.np_random
        th = wrap(self.data.qpos[1] - math.pi) + self.p["th_bias"] + rng.normal(0, self.p["th_noise"])
        th = round(th / AS5600_LSB) * AS5600_LSB
        thd = self.data.qvel[1] + rng.normal(0, self.p["thd_noise"])
        return np.array([self.x_cmd / self.x_soft, math.sin(th), math.cos(th), self.v_cmd, thd, *self.hist])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self._sample(rng)
        mujoco.mj_resetData(self.model, self.data)
        if rng.uniform() < self.upright_reset_frac:
            self.data.qpos[1] = math.pi + rng.uniform(-0.2, 0.2)
            self.data.qpos[0] = rng.uniform(-0.5, 0.5) * self.x_soft
        else:
            self.data.qpos[1] = rng.uniform(-0.05, 0.05)
        self.x_cmd, self.v_cmd = float(self.data.qpos[0]), 0.0
        self.data.ctrl[0] = self.x_cmd
        self.pending = [0.0] * self.p["delay"]                         # accel commands in flight, one per ms
        self.steps = 0
        self.max_dev = 0.0
        self.hist = [0.0] * self.act_hist
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action[0], -1, 1))
        a_max, v_max = self.p["a_max"], self.p["v_max"]
        hit = False
        for _ in range(SUBSTEPS):
            self.pending.append(a * a_max)
            acc, braking = soft_limit_accel(self.x_cmd, self.v_cmd, self.pending.pop(0), self.x_soft, a_max)
            v_new = float(np.clip(self.v_cmd + acc * PHYS_DT, -v_max, v_max))
            self.v_cmd = 0.0 if braking and v_new * self.v_cmd <= 0 else v_new   # braking ends at rest
            self.x_cmd = float(np.clip(self.x_cmd + self.v_cmd * PHYS_DT, -self.x_soft, self.x_soft))
            self.data.ctrl[0] = self.x_cmd
            mujoco.mj_step(self.model, self.data)
            if abs(self.data.qpos[0]) >= self.x_switch:
                hit = True
                break
        self.max_dev = max(self.max_dev, abs(self.data.qpos[0] - self.x_cmd))
        if self.act_hist:
            self.hist = [a] + self.hist[:-1]
        th = wrap(self.data.qpos[1] - math.pi)
        x = self.data.qpos[0] / self.x_soft
        cost = th ** 2 + K_THETA_DOT * self.data.qvel[1] ** 2 + K_X * x ** 2 + K_XDOT * self.v_cmd ** 2 + K_ACTION * a ** 2
        self.steps += 1
        reward = -cost - (SWITCH_PENALTY if hit else 0.0)
        info = {"theta": th, "upright": abs(th) < math.radians(12), "x": float(self.data.qpos[0]), "switch": hit}
        return self._obs(), reward, hit, self.steps >= self.max_steps, info


gym.register(id="CartPoleRig-v0", entry_point="rlsim.cartpole_rig_env:CartPoleRigEnv", max_episode_steps=MAX_STEPS)
