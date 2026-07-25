"""
Generic domain-randomization wrapper for MuJoCo-backed gymnasium envs.

Real hardware never matches simulation exactly (mass, friction, damping,
motor strength, sensor noise all differ from the sim's nominal values). A
policy trained against one fixed set of physics parameters typically
overfits to that exact simulated world and fails immediately on real
hardware. This wrapper randomizes a configurable set of MuJoCo model/data
parameters at the start of every episode, so the policy has to learn a
control strategy that's robust across a distribution of plausible physics,
not just the nominal case.

Written once, generically, to be reused across the pendulum, SO-100/SO-101
arm, and quadruped tracks - not rebuilt per robot.
"""

import gymnasium as gym
import numpy as np


def _find_mujoco_model(env):
    """Locates the underlying mujoco.MjModel regardless of how deeply the
    env is wrapped. `.unwrapped.model` covers standard gymnasium MuJoCo
    envs; `._env.model` covers loco-mujoco's GymnasiumWrapper, which
    subclasses gymnasium.Env directly rather than wrapping one.
    """
    candidate = getattr(env, "unwrapped", env)
    if hasattr(candidate, "model"):
        return candidate.model
    if hasattr(env, "_env") and hasattr(env._env, "model"):
        return env._env.model
    raise AttributeError(
        "Could not find a mujoco.MjModel on this env (checked "
        ".unwrapped.model and ._env.model)."
    )


class DomainRandomizationWrapper(gym.Wrapper):
    """Randomizes body mass, joint damping/friction, and actuator gear
    (motor strength) each episode, plus optional additive observation
    noise (sensor noise).

    Parameters
    ----------
    env : gymnasium.Env
        A MuJoCo-backed env (must expose `.unwrapped.model`/`.unwrapped.data`).
    mass_range : tuple(float, float)
        Multiplicative range applied to each body's nominal mass, e.g.
        (0.7, 1.3) means +/-30%.
    damping_range : tuple(float, float)
        Multiplicative range applied to each DOF's nominal joint damping.
    friction_range : tuple(float, float)
        Multiplicative range applied to each geom's nominal friction.
    gear_range : tuple(float, float)
        Multiplicative range applied to each actuator's nominal gear
        (motor strength/torque scaling).
    obs_noise_std : float
        Std of zero-mean Gaussian noise added to observations each step
        (sensor noise). 0 disables it.
    seed : int, optional
        Seed for the randomization RNG (separate from the env's own RNG).
    """

    def __init__(
        self,
        env,
        mass_range=(0.7, 1.3),
        damping_range=(0.5, 1.5),
        friction_range=(0.5, 1.5),
        gear_range=(0.8, 1.2),
        obs_noise_std=0.0,
        seed=None,
    ):
        super().__init__(env)
        model = _find_mujoco_model(env)

        self.mass_range = mass_range
        self.damping_range = damping_range
        self.friction_range = friction_range
        self.gear_range = gear_range
        self.obs_noise_std = obs_noise_std
        self._rng = np.random.default_rng(seed)

        # Cache nominal values so randomization is always relative to the
        # model's original parameters, not compounded across resets.
        self._nominal_mass = model.body_mass.copy()
        self._nominal_damping = model.dof_damping.copy()
        self._nominal_friction = model.geom_friction.copy()
        self._nominal_gear = model.actuator_gear.copy()

        self.last_params = {}  # exposed for logging/eval (what was sampled)

    def _randomize(self):
        model = _find_mujoco_model(self.env)

        mass_scale = self._rng.uniform(*self.mass_range, size=self._nominal_mass.shape)
        damping_scale = self._rng.uniform(*self.damping_range, size=self._nominal_damping.shape)
        friction_scale = self._rng.uniform(*self.friction_range, size=self._nominal_friction.shape)
        gear_scale = self._rng.uniform(*self.gear_range, size=self._nominal_gear.shape)

        model.body_mass[:] = self._nominal_mass * mass_scale
        model.dof_damping[:] = self._nominal_damping * damping_scale
        model.geom_friction[:] = self._nominal_friction * friction_scale
        model.actuator_gear[:] = self._nominal_gear * gear_scale

        self.last_params = {
            "mass_scale_mean": float(mass_scale.mean()),
            "damping_scale_mean": float(damping_scale.mean()),
            "friction_scale_mean": float(friction_scale.mean()),
            "gear_scale_mean": float(gear_scale.mean()),
        }

    def _add_obs_noise(self, obs):
        if self.obs_noise_std <= 0:
            return obs
        return obs + self._rng.normal(0.0, self.obs_noise_std, size=obs.shape).astype(obs.dtype)

    def reset(self, **kwargs):
        self._randomize()
        obs, info = self.env.reset(**kwargs)
        info["domain_rand_params"] = self.last_params
        return self._add_obs_noise(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._add_obs_noise(obs), reward, terminated, truncated, info


def fixed_params_env(env, mass_scale=1.0, damping_scale=1.0, friction_scale=1.0, gear_scale=1.0):
    """Applies one FIXED (non-random) parameter scaling to a MuJoCo env's
    model, for evaluating a domain-randomized policy at specific held-out
    points in the randomization range (not the nominal case) - e.g. worst-
    case corners, not just the average. Mutates and returns the same env.
    """
    model = _find_mujoco_model(env)
    model.body_mass[:] = model.body_mass * mass_scale
    model.dof_damping[:] = model.dof_damping * damping_scale
    model.geom_friction[:] = model.geom_friction * friction_scale
    model.actuator_gear[:] = model.actuator_gear * gear_scale
    return env
