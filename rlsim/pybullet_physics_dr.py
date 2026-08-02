"""
Physics-parameter domain randomization for PyBullet-backed envs
(gym_pybullet_drones), 2026-08-02 - the missing piece flagged when the
action-latency thread reached the quadcopter (`RESEARCH-GOAL.md`'s
"Extending the action-latency thread to Tier 4" / world-model-belief
sections): `DomainRandomizationWrapper`'s physics-randomization half
(`rlsim/domain_randomization.py`) only knows how to touch a MuJoCo
model's arrays and can't do anything for a PyBullet body.

Two DR axes, the most literature-grounded and clearly meaningful for a
quadrotor (matching the spirit of the MuJoCo wrapper's mass_range/
gear_range without trying to invent friction/damping analogues that
don't map cleanly onto rotor aerodynamics):
- mass_range: multiplicative payload/mass variation, applied via
  `pybullet.changeDynamics(drone_id, -1, mass=...)` - PyBullet's own
  rigid-body mass, NOT `env.M` (a cached Python attribute used only to
  compute derived constants like HOVER_RPM/MAX_RPM/MAX_THRUST once at
  __init__ - changing it after the fact would not affect the actual
  simulated dynamics at all in Physics.PYB mode, which is what
  HoverAviary/WaypointAviary use).
- thrust_coeff_range: multiplicative motor-strength/degradation
  variation, applied by directly setting `env.KF`/`env.KM` (the thrust
  and torque coefficients) - unlike mass, these two ARE read fresh from
  the Python attribute on every physics step (`BaseAviary._physics`),
  so a plain attribute assignment is sufficient, no PyBullet-engine call
  needed. KM is scaled by the same factor as KF (one motor-strength
  knob, not two independent ones - a physically weaker motor produces
  proportionally less thrust AND less reaction torque).

Both parameters must be re-randomized in `reset()`, not once in
`__init__`: `BaseAviary.reset()` calls `p.resetSimulation()` and reloads
the drone's URDF from scratch every episode (verified by reading
`BaseAviary.reset()`'s source - not assumed), so any previous episode's
`changeDynamics` call is wiped, and `env.KF`/`env.KM` on a freshly-reset
env are already back to their true URDF-nominal values. Nominal values
are cached from the FIRST reset (before any randomization has been
applied), so re-randomization is always relative to the true nominal,
never compounded across episodes - same discipline as
`DomainRandomizationWrapper`'s own nominal-caching for MuJoCo models.

Deliberately NOT touching inertia (`localInertiaDiagonal` via the same
`changeDynamics` call would technically work, per PyBullet's API) or
drag/ground-effect coefficients - scoped down to the two axes actually
verified and needed for the immediate next step (combining with the
drone's already-validated world-model belief fix), not a from-scratch
reimplementation of every physics-DR knob the MuJoCo wrapper has.
Extend here if a later experiment needs more.

Verified BOTH axes actually perturb the simulated dynamics in the
expected physical direction (not just that the API calls succeed) via
`_self_test()` below: at identical nominal-hover-RPM thrust, a 1.3x-mass
drone consistently rises less over 20 steps than nominal (heavier
requires more thrust for the same acceleration), and a 0.8x-thrust-
coefficient drone also rises less (weaker motors produce less thrust at
the same RPM). Exact z values vary run to run (env.reset() itself has
some randomness) - the direction is what's been checked and holds.

Run the self-test: ./scripts/run.sh python -m rlsim.pybullet_physics_dr
"""

import gymnasium as gym
import numpy as np


class PyBulletPhysicsDRWrapper(gym.Wrapper):
    """Randomizes drone mass and thrust/torque coefficient each episode.
    See module docstring for why these two axes, and why randomization
    has to happen in reset() rather than __init__.

    Parameters
    ----------
    env : gymnasium.Env
        A gym_pybullet_drones-backed env (must expose `.unwrapped.M`,
        `.KF`, `.KM`, `.DRONE_IDS`, `.CLIENT` - true of BaseAviary and
        everything built on it, e.g. HoverAviary/WaypointAviary).
    mass_range : tuple(float, float)
        Multiplicative range applied to the drone's nominal mass.
    thrust_coeff_range : tuple(float, float)
        Multiplicative range applied to the nominal thrust (KF) AND
        torque (KM) coefficients together (one motor-strength knob).
    seed : int, optional
        Seed for the randomization RNG (separate from the env's own RNG).
    """

    def __init__(self, env, mass_range=(0.8, 1.2), thrust_coeff_range=(0.85, 1.15), seed=None):
        super().__init__(env)
        self.mass_range = mass_range
        self.thrust_coeff_range = thrust_coeff_range
        self._rng = np.random.default_rng(seed)
        self._nominal_mass = None
        self._nominal_kf = None
        self._nominal_km = None
        self.last_params = {}

    def _randomize(self):
        import pybullet as p  # local import - only needed here, keeps module import light

        base = self.env.unwrapped
        if self._nominal_mass is None:
            # First call: base's own M/KF/KM are still the true URDF
            # nominal (this runs right after reset(), before any
            # changeDynamics call has ever been made on this wrapper).
            self._nominal_mass = base.M
            self._nominal_kf = base.KF
            self._nominal_km = base.KM

        mass_scale = float(self._rng.uniform(*self.mass_range))
        thrust_scale = float(self._rng.uniform(*self.thrust_coeff_range))

        drone_id = base.DRONE_IDS[0]
        p.changeDynamics(drone_id, -1, mass=self._nominal_mass * mass_scale, physicsClientId=base.CLIENT)
        base.KF = self._nominal_kf * thrust_scale
        base.KM = self._nominal_km * thrust_scale

        self.last_params = {"mass_scale": mass_scale, "thrust_coeff_scale": thrust_scale}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._randomize()
        info["physics_dr_params"] = self.last_params
        return obs, info


def _self_test():
    """Reproduces the two behavioral checks from the module docstring -
    run standalone to reverify this still holds (e.g. after a
    gym_pybullet_drones version bump) rather than trusting the docstring
    forever. Not a pytest-style assert suite - deliberately simple,
    printed output an engineer reads and judges, same convention as this
    project's other diagnostic scripts.
    """
    from rlsim.gpu_bootstrap import ensure_gpu_preload

    ensure_gpu_preload()

    import pybullet as p
    from gym_pybullet_drones.envs.HoverAviary import HoverAviary

    print("=== Mass randomization sanity check ===")
    for scale in [1.0, 1.3]:
        env = HoverAviary()
        obs, info = env.reset()
        nominal_mass, hover_rpm = env.M, env.HOVER_RPM
        p.changeDynamics(env.DRONE_IDS[0], -1, mass=nominal_mass * scale, physicsClientId=env.CLIENT)
        for _ in range(20):
            env._physics(np.full(4, hover_rpm), 0)
            p.stepSimulation(physicsClientId=env.CLIENT)
        pos, _ = p.getBasePositionAndOrientation(env.DRONE_IDS[0], physicsClientId=env.CLIENT)
        print(f"  mass_scale={scale}: z after 20 steps of nominal-hover-RPM thrust = {pos[2]:.4f}")
        env.close()

    print("=== Thrust-coefficient randomization sanity check ===")
    for scale in [1.0, 0.8]:
        env = HoverAviary()
        obs, info = env.reset()
        nominal_kf, hover_rpm = env.KF, env.HOVER_RPM
        env.KF = nominal_kf * scale
        for _ in range(20):
            env._physics(np.full(4, hover_rpm), 0)
            p.stepSimulation(physicsClientId=env.CLIENT)
        pos, _ = p.getBasePositionAndOrientation(env.DRONE_IDS[0], physicsClientId=env.CLIENT)
        print(f"  thrust_coeff_scale={scale}: z after 20 steps = {pos[2]:.4f}")
        env.close()

    print("Expect: higher mass_scale -> lower z; lower thrust_coeff_scale -> lower z.")
    print("(confirmed 2026-08-02 - exact z values vary run to run since env.reset() "
          "itself has some randomness, but the direction has held every time checked.)")


if __name__ == "__main__":
    _self_test()
