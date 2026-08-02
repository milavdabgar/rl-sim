"""
Generic domain-randomization wrapper for MuJoCo-backed gymnasium envs.

Real hardware never matches simulation exactly (mass, friction, damping,
motor strength, sensor noise, and command latency all differ from the
sim's nominal values). A policy trained against one fixed set of physics
parameters typically overfits to that exact simulated world and fails
immediately on real hardware. This wrapper randomizes a configurable set
of MuJoCo model/data parameters at the start of every episode, so the
policy has to learn a control strategy that's robust across a distribution
of plausible physics, not just the nominal case.

Written once, generically, to be reused across the pendulum, SO-100/SO-101
arm, and quadruped tracks - not rebuilt per robot.

Default ranges grounded in published sim-to-real quadruped/legged-robot
work rather than picked arbitrarily (2026-07-25 literature pass, see
RESEARCH-GOAL.md for the specific search and citations):
  - friction: commonly randomized ~0.5-1.25x nominal (rubber feet on
    surfaces from rubber to carpet) or ~0.7-1.3x in other work.
  - motor strength / gear: ~0.9-1.1x (conservative) up to ~0.5-1.5x
    (aggressive) depending on the paper; this project defaults to a
    middle-ground ~0.8-1.2x.
  - mass: base/trunk mass commonly randomized ~+/-20%; some papers instead
    add an independent payload mass term (0-3kg / 0-5kg range) rather than
    a multiplicative scale - this wrapper uses the simpler multiplicative
    form throughout for consistency across very different robots.
  - actuator command latency: delaying torque/position commands by
    0-3ms up to 0-10ms is reported in different studies; modeled here in
    whole control-step units (translate to ms via the env's own control
    rate) since sub-step delay isn't meaningful at a fixed simulation dt.
  - sensor noise: real encoders/IMUs have channel-specific noise scales
    that differ by an order of magnitude or more (e.g. joint position
    noise ~+/-0.01 rad vs. angular velocity noise ~+/-0.2 rad/s) - a single
    flat noise_std applied uniformly across every observation channel,
    the original version of this wrapper, doesn't reflect that. `obs_noise_std`
    now also accepts a per-channel array so callers who know their own
    env's observation layout can supply realistic per-channel scales;
    passing a scalar keeps the old uniform behavior for backward
    compatibility / envs where per-channel semantics aren't easily known.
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
    (motor strength) each episode, plus optional per-channel observation
    noise (sensor noise) and optional actuator command latency.

    Parameters
    ----------
    env : gymnasium.Env
        A MuJoCo-backed env (must expose `.unwrapped.model`/`.unwrapped.data`).
    mass_range : tuple(float, float)
        Multiplicative range applied to each body's nominal mass.
    damping_range : tuple(float, float)
        Multiplicative range applied to each DOF's nominal joint damping.
    friction_range : tuple(float, float)
        Multiplicative range applied to each geom's nominal friction.
        Literature default ~0.5-1.25x (see module docstring).
    gear_range : tuple(float, float)
        Multiplicative range applied to each actuator's nominal gear
        (motor strength/torque scaling).
    obs_noise_std : float or array-like
        Std of zero-mean Gaussian noise added to observations each step
        (sensor noise). A scalar applies uniformly to every observation
        dimension (matches the original, less realistic behavior); an
        array of the same shape as the observation applies a different
        std per channel - use this when the caller knows which
        observation indices are position-like vs. velocity-like, since
        real sensor noise differs by an order of magnitude between them.
        0 (or an all-zero array) disables it.
    Physics-parameter randomization (mass/damping/friction/gear) requires a
    MuJoCo-backed env; action-latency modeling and observation noise do not
    and work on any gymnasium env. If all four ranges are exactly (1.0, 1.0)
    - this project's established NO_OP_RANGE convention for disabling
    physics randomization while keeping the wrapper's other mechanisms - the
    MuJoCo model lookup is skipped entirely, so the wrapper can also be used
    on non-MuJoCo envs (e.g. gym_pybullet_drones' PyBullet backend) as long
    as physics randomization stays off for them.

    action_latency_range : tuple(int, int), optional
        Inclusive range of whole control-step delays applied to actions
        (e.g. (0, 2) means 0, 1, or 2 steps of delay, resampled every
        episode). Modeled with a small FIFO buffer of pending actions.
        None disables latency modeling (default - opt-in, since it
        changes the effective action semantics).
    expose_action_history : bool, optional
        Whether to append the last `action_history_len` raw (pre-delay)
        actions to the observation (zero-padded at the start of an
        episode). Without this, randomized action latency makes the env a
        POMDP: the policy sees a state transition that doesn't match the
        action it just sent, with the delay itself hidden and resampled
        every episode, and (checked directly, 2026-07-27, see
        RESEARCH-GOAL.md) this alone is enough to defeat learning entirely
        even with physics held fixed and no other randomization. Exposing
        the pending-action queue restores the Markov property w.r.t. the
        policy's own actions, giving it the information needed to
        compensate for the delay instead of just tolerating it. False by
        default (opt-in) since it changes the observation space shape -
        not safe to flip on for an existing trained policy without
        retraining. Independent of action_latency_range (rather than
        derived from it) so an eval env with latency turned off can still
        expose a matching-shape (all-zero) history and share an
        observation space with a training env that has latency on.
    action_history_len : int, optional
        How many recent actions to expose when expose_action_history is
        True. Should be >= the max of action_latency_range in whichever
        env variant actually has latency on, so the full pending-action
        queue fits. Required if expose_action_history is True. Also used
        (as the normalizer) when expose_latency_value is True.
    expose_latency_value : bool, optional
        Whether to append the current episode's sampled latency (steps of
        delay, normalized by action_history_len) as an extra observation
        scalar. Checked directly (2026-07-27, see RESEARCH-GOAL.md):
        expose_action_history ALONE does not fix the action-latency
        failure - two different active delays can produce the same
        (state, action-history) tuple but different next states, so the
        env is still a POMDP without this. Combined with
        expose_action_history, this gives the policy everything needed to
        know exactly which queued action is about to be applied. Not
        realistic for actual sim-to-real transfer (real hardware doesn't
        report its own command latency) - this is an oracle ablation to
        isolate whether the missing ingredient is the delay *value*
        itself, not a proposed real-world fix.
    seed : int, optional
        Seed for the randomization RNG (separate from the env's own RNG).
    """

    def __init__(
        self,
        env,
        mass_range=(0.8, 1.2),
        damping_range=(0.7, 1.3),
        friction_range=(0.5, 1.25),
        gear_range=(0.8, 1.2),
        obs_noise_std=0.0,
        action_latency_range=None,
        expose_action_history=False,
        action_history_len=None,
        expose_latency_value=False,
        seed=None,
    ):
        super().__init__(env)

        if expose_action_history or expose_latency_value:
            assert action_history_len is not None and action_history_len > 0, (
                "action_history_len is required (and must be > 0) when "
                "expose_action_history or expose_latency_value is True"
            )

        self.mass_range = mass_range
        self.damping_range = damping_range
        self.friction_range = friction_range
        self.gear_range = gear_range
        self.obs_noise_std = obs_noise_std
        self.action_latency_range = action_latency_range
        self.expose_action_history = expose_action_history
        self.expose_latency_value = expose_latency_value
        self._rng = np.random.default_rng(seed)

        # Physics-param randomization needs a MuJoCo model; skip the lookup
        # entirely when all four ranges are the established NO_OP_RANGE
        # (1.0, 1.0) convention, so this wrapper also works on non-MuJoCo
        # envs (e.g. gym_pybullet_drones) when only latency/obs-noise are
        # wanted. Cache nominal values so randomization is always relative
        # to the model's original parameters, not compounded across resets.
        self._randomize_physics = not all(
            r == (1.0, 1.0) for r in (mass_range, damping_range, friction_range, gear_range)
        )
        if self._randomize_physics:
            model = _find_mujoco_model(env)
            self._nominal_mass = model.body_mass.copy()
            self._nominal_damping = model.dof_damping.copy()
            self._nominal_friction = model.geom_friction.copy()
            self._nominal_gear = model.actuator_gear.copy()

        self._action_buffer = []
        self._current_latency = 0

        if self.expose_action_history or self.expose_latency_value:
            self._history_len = action_history_len

        if self.expose_action_history:
            self._action_history = [
                np.zeros(env.action_space.shape, dtype=np.float32)
                for _ in range(self._history_len)
            ]

        obs_low, obs_high = env.observation_space.low, env.observation_space.high
        if self.expose_action_history:
            obs_low = np.concatenate([obs_low, np.tile(env.action_space.low, self._history_len)])
            obs_high = np.concatenate([obs_high, np.tile(env.action_space.high, self._history_len)])
        if self.expose_latency_value:
            obs_low = np.concatenate([obs_low, [0.0]])
            obs_high = np.concatenate([obs_high, [1.0]])
        if self.expose_action_history or self.expose_latency_value:
            self.observation_space = gym.spaces.Box(
                low=obs_low, high=obs_high, dtype=env.observation_space.dtype,
            )

        self.last_params = {}  # exposed for logging/eval (what was sampled)

    def _randomize(self):
        self.last_params = {}

        if self._randomize_physics:
            model = _find_mujoco_model(self.env)

            mass_scale = self._rng.uniform(*self.mass_range, size=self._nominal_mass.shape)
            damping_scale = self._rng.uniform(*self.damping_range, size=self._nominal_damping.shape)
            friction_scale = self._rng.uniform(*self.friction_range, size=self._nominal_friction.shape)
            gear_scale = self._rng.uniform(*self.gear_range, size=self._nominal_gear.shape)

            model.body_mass[:] = self._nominal_mass * mass_scale
            model.dof_damping[:] = self._nominal_damping * damping_scale
            model.geom_friction[:] = self._nominal_friction * friction_scale
            model.actuator_gear[:] = self._nominal_gear * gear_scale

            self.last_params.update({
                "mass_scale_mean": float(mass_scale.mean()),
                "damping_scale_mean": float(damping_scale.mean()),
                "friction_scale_mean": float(friction_scale.mean()),
                "gear_scale_mean": float(gear_scale.mean()),
            })

        if self.action_latency_range is not None:
            self._current_latency = int(self._rng.integers(
                self.action_latency_range[0], self.action_latency_range[1] + 1))
        self._action_buffer = []

        if self.expose_action_history:
            for a in self._action_history:
                a[:] = 0.0

        self.last_params["action_latency_steps"] = self._current_latency

    def _add_obs_noise(self, obs):
        std = self.obs_noise_std
        if np.isscalar(std):
            if std <= 0:
                return obs
        elif not np.any(std):
            return obs
        return obs + self._rng.normal(0.0, std, size=obs.shape).astype(obs.dtype)

    def _delay_action(self, action):
        if self.action_latency_range is None or self._current_latency == 0:
            return action
        self._action_buffer.append(action)
        if len(self._action_buffer) > self._current_latency:
            return self._action_buffer.pop(0)
        # Buffer not full yet (start of episode) - hold the first action
        # rather than acting on an empty history.
        return self._action_buffer[0]

    def _augment_obs(self, obs):
        parts = [obs]
        if self.expose_action_history:
            parts.extend(self._action_history)
        if self.expose_latency_value:
            parts.append(np.array([self._current_latency / self._history_len], dtype=np.float32))
        if len(parts) == 1:
            return obs
        return np.concatenate(parts).astype(obs.dtype)

    def reset(self, **kwargs):
        self._randomize()
        obs, info = self.env.reset(**kwargs)
        info["domain_rand_params"] = self.last_params
        return self._augment_obs(self._add_obs_noise(obs)), info

    def step(self, action):
        delayed_action = self._delay_action(action)
        obs, reward, terminated, truncated, info = self.env.step(delayed_action)
        if self.expose_action_history:
            self._action_history.pop(0)
            self._action_history.append(np.asarray(action, dtype=np.float32))
        return self._augment_obs(self._add_obs_noise(obs)), reward, terminated, truncated, info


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
