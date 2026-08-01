"""
Rotary inverted pendulum (Furuta pendulum) - the actual software deliverable
for the planned Stage 1 SSIP hardware grant (real motor + AS5600 encoder,
sim-to-real pipeline), not just another curriculum gym env.

Design matches the hardware cited in the roadmap,
`ferrolho/rotary-inverted-pendulum` (MIT licensed, cloned read-only into
references/ for inspection - not vendored or imported directly). This is
an independent reimplementation, not a port: our own gym.Env/MJCF, built
fresh, but every physical constant below is cited from that repo's real,
CAD- and sysid-measured values rather than guessed, and the design
decisions (action mode, reward form, no hard-stop termination) are
informed by real findings documented in their commit history/comments.

Grounded values (source: references/rotary-inverted-pendulum, 2026-07-25):
  - Arm: length 0.065 m, mass 0.030 kg, COM 0.035 m from the motor shaft
    (`pendulum_env.py`'s ARM_LENGTH_M/ARM_MASS_KG/ARM_COM_M - measured
    from OnShape CAD + a kitchen scale after their 1-bearing rebuild).
  - Pendulum: mass 0.014 kg, COM 0.051 m from the swing axis, I_com_swing
    8.06e-6 kg*m^2 (`pendulum_geometry.py`, parsed from their URDF -
    cross-validated against a real free-swing sysid period to within 1%,
    per their `sysid_params.json`).
  - Pendulum joint friction: viscous 9.899e-6 N*m*s, Coulomb (dry)
    1.846e-5 N*m - real system-identified values from an actual free-swing
    recording (`sysid_params.json`'s "pendulum.derived" section), not a
    literature estimate like every other DR default in this project so far.
  - Motor hard limit +/-135 deg, safe operating limit +/-125 deg
    (`MOTOR_LIMIT_RAD`/`MOTOR_SAFE_LIMIT_RAD` - the lid-boss mechanical
    stop and the policy's commanded-safe margin against it).
  - Action mode: "accel" (their current default/deployed mode) - action in
    [-1,1] maps to a commanded angular ACCELERATION (max 150 rad/s^2),
    integrated to a velocity (capped at 3.5 rad/s) and then a position
    target each control tick, fed to a stiff position actuator modelling
    the real stepper (which behaves as a near-rigid position source, not
    a torque source - a real, important hardware detail, not a
    simplification of convenience).
  - Reward: their "canonical Quanser quadratic-cost" 5-term form
    (`reward.py`'s `RewardWeights` defaults) - real, hard-won weights,
    including reward_action_weight=0.20 specifically increased from an
    initial 0.05 after their real SAC run converged on a jittery
    "active-correction" attractor at equal reward to a calm one.
  - Deliberately NOT adding hard termination on hitting the motor's
    safety limit: their own audit (referenced in `reward.py`'s
    `k_alive_offset` docstring, "audit finding F1") found that combining
    an all-negative quadratic cost with hard-stop termination makes
    crashing into the rail a competitive local optimum ("hanging costs
    ~-4000 over an episode, crashing into the rail costs ~-200..-500").
    Fixed-horizon truncation only, no early termination, avoids this
    failure mode by construction rather than needing their alive-offset
    fix.

Deliberately NOT replicated here (documented honestly as scope, not
silently dropped): their firmware-accurate observation model (quantised
encoder/step resolution, windowed finite-difference velocities, staleness
delay), observation frame-stacking, upright-reset curriculum mixing, and
the extras in their reward (stillness bonus, alive offset, motor-jerk
penalty). Those are real, hard-won additions for actually closing their
sim-to-real gap on THEIR rig; this is a first, genuinely-grounded but
simpler baseline appropriate for a not-yet-built rig, reusing this
project's own generic `DomainRandomizationWrapper`/`ControlBridge`
(rather than their bespoke DR/transport-delay machinery) per the roadmap's
"write once, reuse across every hardware target" plan. Closing that gap
further once real hardware exists is documented future work.
"""

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.spaces import Box

GRAVITY = 9.81

ARM_LENGTH_M = 0.065
ARM_MASS_KG = 0.030
ARM_COM_M = 0.035

PENDULUM_MASS_KG = 0.014
PENDULUM_COM_M = 0.051
PENDULUM_I_COM_SWING_KG_M2 = 8.06e-6
PENDULUM_VISCOUS_FRICTION = 9.899130726538984e-06
PENDULUM_COULOMB_FRICTION = 1.846467096315846e-05

MOTOR_LIMIT_RAD = math.radians(135.0)
MOTOR_SAFE_LIMIT_RAD = math.radians(125.0)

MAX_ACCEL_RAD_S2 = 150.0
MAX_VELOCITY_RAD_S = 3.5

CONTROL_FREQ_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_FREQ_HZ
PHYSICS_TIMESTEP = 0.001
FRAME_SKIP = round(CONTROL_DT / PHYSICS_TIMESTEP)  # 20
EPISODE_LENGTH_S = 8.0
MAX_EPISODE_STEPS = round(EPISODE_LENGTH_S * CONTROL_FREQ_HZ)  # 400

# Reward weights - canonical Quanser quadratic-cost form, real tuned
# defaults from reward.py's RewardWeights (not re-derived here).
K_PEN_VEL = 0.001
K_MOTOR_POS = 0.5
K_MOTOR_VEL = 0.005
K_ACTION = 0.20


def _arm_inertia_about_motor():
    arm_I_self = ARM_MASS_KG * ARM_LENGTH_M ** 2 / 12.0  # thin-rod approx
    return arm_I_self + ARM_MASS_KG * ARM_COM_M ** 2


def _motor_joint_inertia(pendulum_com_m, pendulum_i_com_swing):
    """Total inertia the motor actuator sees: arm (parallel-axis) + pendulum
    mass concentrated at the arm tip + pendulum's own inertia about its
    swing joint. Used only to critically damp the position actuator's kv
    gain - matches the derivation in the cited reference's build_mjcf().
    Takes the pendulum's physical params as arguments (rather than reading
    the module globals directly) so a physically-different pendulum
    (2026-07-31 causal action-latency-crossover sweep - see
    RESEARCH-GOAL.md) gets a correctly-recomputed, self-consistent motor
    gain, not one sized for the nominal hardware regardless of what
    pendulum is actually attached.
    """
    I_arm_about_motor = _arm_inertia_about_motor()
    I_pen_at_arm_tip = PENDULUM_MASS_KG * ARM_LENGTH_M ** 2
    I_pen_self = PENDULUM_MASS_KG * pendulum_com_m ** 2 + pendulum_i_com_swing
    return I_arm_about_motor + I_pen_at_arm_tip + I_pen_self


def build_mjcf(pendulum_com_m=PENDULUM_COM_M, pendulum_i_com_swing=PENDULUM_I_COM_SWING_KG_M2) -> str:
    """pendulum_com_m/pendulum_i_com_swing default to the grounded nominal
    hardware values but are overridable - the 2026-07-31 causal sweep
    testing whether action-latency sensitivity is governed by the
    pendulum's own local instability timescale (omega = sqrt(m*g*l/(I +
    m*l^2)), see RESEARCH-GOAL.md) varies exactly these two parameters
    while holding the arm, motor limits, control rate, and reward
    unchanged. PENDULUM_MASS_KG is deliberately NOT made a sweep parameter
    here - its effect on omega is largely absorbed by these two (l and I
    already span the relevant range), and keeping mass fixed avoids also
    having to re-derive whether e.g. gripper/motor torque limits would
    need rescaling for a genuinely heavier pendulum.
    """
    arm_I_self = ARM_MASS_KG * ARM_LENGTH_M ** 2 / 12.0
    I_motor_joint = _motor_joint_inertia(pendulum_com_m, pendulum_i_com_swing)
    kp = 1000.0
    kv = 2.0 * math.sqrt(kp * I_motor_joint)  # critical damping

    return f"""<?xml version="1.0"?>
<mujoco model="rotary_inverted_pendulum">
  <option timestep="{PHYSICS_TIMESTEP}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"/>

  <default>
    <joint armature="0"/>
    <geom contype="0" conaffinity="0"/>
  </default>

  <worldbody>
    <light diffuse="0.7 0.7 0.7" pos="0 0 1" dir="0 0 -1"/>

    <body name="arm" pos="0 0 0">
      <joint name="motor_joint" type="hinge" axis="0 0 1"
             range="-{MOTOR_LIMIT_RAD} {MOTOR_LIMIT_RAD}" limited="true"
             damping="0.0001" frictionloss="0"/>
      <inertial pos="{ARM_COM_M} 0 0" mass="{ARM_MASS_KG}"
                diaginertia="1e-6 {arm_I_self} {arm_I_self}"/>
      <geom name="arm_visual" type="capsule"
            fromto="0 0 0 {ARM_LENGTH_M} 0 0" size="0.004"
            rgba="0.4 0.6 0.8 1"/>

      <body name="pendulum" pos="{ARM_LENGTH_M} 0 0">
        <!-- qpos=0 is the natural hanging-straight-down equilibrium
             (COM at local -z, no rotation) - matches real rig startup.
             qpos=pi is upright (the goal). theta (reward/obs convention,
             0=upright) is computed in Python as wrap_to_pi(qpos - pi). -->
        <joint name="pendulum_joint" type="hinge" axis="1 0 0"
               damping="{PENDULUM_VISCOUS_FRICTION}"
               frictionloss="{PENDULUM_COULOMB_FRICTION}"/>
        <inertial pos="0 0 -{pendulum_com_m}" mass="{PENDULUM_MASS_KG}"
                  diaginertia="{pendulum_i_com_swing} {pendulum_i_com_swing} 1e-7"/>
        <geom name="pendulum_visual" type="capsule"
              fromto="0 0 0 0 0 -{pendulum_com_m * 2}" size="0.003"
              rgba="0.8 0.4 0.4 1"/>
        <geom name="pendulum_tip" type="sphere" pos="0 0 -{pendulum_com_m * 2}"
              size="0.006" rgba="0.9 0.7 0.2 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="motor" joint="motor_joint"
              kp="{kp}" kv="{kv}"
              ctrlrange="-{MOTOR_SAFE_LIMIT_RAD} {MOTOR_SAFE_LIMIT_RAD}"/>
  </actuator>
</mujoco>
"""


def _wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class RotaryInvertedPendulumEnv(gym.Env):
    """Swing-up + balance task on the rotary inverted pendulum.

    Action (1-dim, in [-1, 1]): commanded angular ACCELERATION for the arm
    motor, scaled by MAX_ACCEL_RAD_S2. Integrated each control tick to a
    velocity (capped at MAX_VELOCITY_RAD_S) and then a position target fed
    to the stiff position actuator - matches the real rig's stepper, which
    is a rigid position source, not a torque source.

    Observation (5-dim): [motor_pos, sin(theta), cos(theta), motor_vel,
    pendulum_vel], theta = 0 at upright (the goal), matching the cited
    reference's own observation convention.
    """

    metadata = {"render_modes": [], "render_fps": CONTROL_FREQ_HZ}

    def __init__(self, render_mode=None, upright_reset_frac=0.0,
                 pendulum_com_m=PENDULUM_COM_M,
                 pendulum_i_com_swing=PENDULUM_I_COM_SWING_KG_M2,
                 episode_steps=MAX_EPISODE_STEPS,
                 theta_tolerance_rad=0.0):
        """
        upright_reset_frac : fraction of episodes that start near upright
            instead of hanging (default 0.0 - legacy hanging-only, matches
            the module docstring's design). With hanging-only resets, the
            balance/catch skill only ever receives gradient after a
            successful swing-up - the cited reference project documents
            hitting exactly this brittleness with vanilla on-policy
            training and fixes it the same way: mixing in near-upright
            starts so balance is learnable directly, decoupled from
            swing-up. Not the default because it changes what the trained
            policy actually demonstrates (balance-from-near-upright vs.
            full swing-up-from-hang) - opt-in per training run.
        pendulum_com_m / pendulum_i_com_swing : override the pendulum's
            physical COM distance / moment of inertia about its own swing
            axis, both default to the grounded nominal hardware values.
            Added 2026-07-31 for the causal action-latency-crossover sweep
            (see RESEARCH-GOAL.md) - these two parameters directly set the
            pendulum's own local instability growth rate omega =
            sqrt(m*g*l/(I+m*l^2)) near the upright equilibrium, letting
            the same delay (in real seconds) be tested against a swept
            instability timescale on the exact same system, rather than
            comparing across genuinely different embodiments.
        episode_steps / theta_tolerance_rad : override the episode length
            and add a dead-band to the theta cost term, both default to
            the original pendulum-native behavior (400 steps, pure
            theta^2). Added 2026-08-01 for the task-structure isolation
            test (see RESEARCH-GOAL.md) - these make episodes SO-101-like
            (much longer relative to the dynamics timescale) or the
            reward SO-101-like (forgiving of small deviations, like a
              generous success radius) while holding physics/R fixed, to
            separate "task structure" from "R" as the driver of
            action-latency sensitivity. NOTE: when constructing via
            gym.make(ENV_ID, episode_steps=N, ...), also pass
            max_episode_steps=N to gym.make() itself - gymnasium wraps
            every env in its own TimeLimit at the value registered at
            gym.register() time (400) unless overridden there too, which
            would otherwise silently cap episodes at 400 regardless of
            this param.
        """
        self.render_mode = render_mode
        self.upright_reset_frac = upright_reset_frac
        self._max_episode_steps = episode_steps
        self._theta_tolerance_rad = theta_tolerance_rad
        xml = build_mjcf(pendulum_com_m=pendulum_com_m, pendulum_i_com_swing=pendulum_i_com_swing)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = FRAME_SKIP
        self.dt = self.model.opt.timestep * self.frame_skip

        self._motor_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "motor_joint")
        self._pendulum_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "pendulum_joint")
        self._motor_qpos_adr = self.model.jnt_qposadr[self._motor_joint_id]
        self._motor_qvel_adr = self.model.jnt_dofadr[self._motor_joint_id]
        self._pendulum_qpos_adr = self.model.jnt_qposadr[self._pendulum_joint_id]
        self._pendulum_qvel_adr = self.model.jnt_dofadr[self._pendulum_joint_id]

        self.action_space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float64)

        self._motor_vel_target = 0.0
        self._motor_pos_target = 0.0
        self._elapsed_steps = 0

        self.np_random_seeded = np.random.default_rng()

    def _get_theta(self):
        return _wrap_to_pi(self.data.qpos[self._pendulum_qpos_adr] - math.pi)

    def _get_obs(self):
        theta = self._get_theta()
        motor_pos = self.data.qpos[self._motor_qpos_adr]
        motor_vel = self.data.qvel[self._motor_qvel_adr]
        pen_vel = self.data.qvel[self._pendulum_qvel_adr]
        return np.array(
            [motor_pos, math.sin(theta), math.cos(theta), motor_vel, pen_vel],
            dtype=np.float64,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        rng = self.np_random if hasattr(self, "np_random") else self.np_random_seeded
        if self.upright_reset_frac > 0.0 and rng.uniform() < self.upright_reset_frac:
            # Near upright (qpos=pi) - trains the balance/catch skill
            # directly, decoupled from swing-up (see __init__ docstring).
            self.data.qpos[self._pendulum_qpos_adr] = math.pi + rng.uniform(-0.2, 0.2)
        else:
            # Hang down (qpos=0) plus a small noise, matching real rig
            # startup (the pendulum settles near-but-not-exactly straight
            # down, per the cited reference's own DR_THETA_BIAS_MAX_RAD
            # rationale).
            self.data.qpos[self._pendulum_qpos_adr] = rng.uniform(-0.05, 0.05)
        self.data.qpos[self._motor_qpos_adr] = 0.0
        self.data.qvel[:] = 0.0

        self._motor_vel_target = 0.0
        self._motor_pos_target = 0.0
        self._elapsed_steps = 0

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action):
        action = float(np.clip(action[0], -1.0, 1.0))

        commanded_accel = action * MAX_ACCEL_RAD_S2
        self._motor_vel_target = float(np.clip(
            self._motor_vel_target + commanded_accel * self.dt,
            -MAX_VELOCITY_RAD_S, MAX_VELOCITY_RAD_S,
        ))
        self._motor_pos_target = float(np.clip(
            self._motor_pos_target + self._motor_vel_target * self.dt,
            -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD,
        ))

        self.data.ctrl[0] = self._motor_pos_target
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        theta = self._get_theta()
        motor_pos = self.data.qpos[self._motor_qpos_adr]
        motor_vel = self.data.qvel[self._motor_qvel_adr]
        pen_vel = self.data.qvel[self._pendulum_qvel_adr]

        if self._theta_tolerance_rad > 0.0:
            theta_cost = max(0.0, abs(theta) - self._theta_tolerance_rad) ** 2
        else:
            theta_cost = theta ** 2

        cost = (
            theta_cost
            + K_PEN_VEL * pen_vel ** 2
            + K_MOTOR_POS * motor_pos ** 2
            + K_MOTOR_VEL * motor_vel ** 2
            + K_ACTION * action ** 2
        )
        reward = -cost

        self._elapsed_steps += 1
        truncated = self._elapsed_steps >= self._max_episode_steps
        terminated = False  # deliberately no hard-stop termination - see module docstring

        info = {"theta": theta, "upright": bool(abs(theta) < math.radians(15.0))}
        return self._get_obs(), reward, terminated, truncated, info


gym.register(
    id="RotaryInvertedPendulum-v0",
    entry_point="rlsim.rotary_pendulum_env:RotaryInvertedPendulumEnv",
    max_episode_steps=MAX_EPISODE_STEPS,
)
