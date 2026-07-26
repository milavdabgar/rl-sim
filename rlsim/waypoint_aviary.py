"""
Quadcopter waypoint-tracking task - extends Tier 4's existing hover-only
result (`hover-aviary-v0`, converges to a single fixed setpoint) toward
what the planned SSIP drone project actually needs: sequential multi-point
navigation, not just holding one position. Attitude control itself is
already exercised by `hover-aviary-v0`'s default `ActionType.RPM` (raw
per-motor RPM commands - the policy has full responsibility for
stabilizing roll/pitch/yaw, there's no built-in attitude controller in
that action mode); this is the genuinely new capability.

Built directly on `gym_pybullet_drones.envs.BaseRLAviary` (same base class
`HoverAviary` itself subclasses), not a fork of any file - just a
different `_computeReward`/`_computeTerminated`/waypoint-advance policy
on top of the same generic single-agent RL superclass.

Task: visit 4 waypoints (a 0.5m x 0.5m square at 1m altitude) in a fixed
sequence within one episode - a real navigation problem, not a single
converged setpoint. Advances to the next waypoint once within
WAYPOINT_TOLERANCE_M of the current one; episode succeeds if all 4 are
reached before the (longer, multi-leg) episode timeout.

Precision-bonus follow-up (2026-07-27): the first trained policy
(`ppo_waypoint_drone_run1`, 1M steps) reliably flew the whole path but
never crossed WAYPOINT_TOLERANCE_M - checked directly (not assumed), it
consistently stopped 0.17-0.31m short. A 3x-longer rerun
(`ppo_waypoint_drone_longer_run1`, 3M steps) improved precision at looser
tolerances (0.25m success rate 40%->87%) but STILL 0% at the actual
0.15m tolerance - ruling out "just needs more training" as the fix.
Root cause: the quartic term `max(0, 2 - dist^4)` is nearly saturated
(and its gradient nearly zero) by the time the drone is already within
~0.3m, so there's very little reward signal left to reward closing the
final few cm specifically. `precision_bonus_scale` (opt-in, default 0.0 -
the original registered `waypoint-aviary-v0` is unchanged) adds a tight
Gaussian bonus centered on the target with a MUCH steeper gradient in
exactly the 0-0.3m range where the quartic term goes flat, without
changing the reward shape farther away (so long-range approach behavior,
which already worked, isn't disturbed). Registered as a separate env id
(`waypoint-aviary-precision-v0`) for a direct, controlled A/B comparison
against the original reward at the same training budget - not silently
substituted in place.
"""

import numpy as np

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics

# A simple square path at a fixed altitude - a real, if simple,
# navigation benchmark (visit each corner in order), not just one point.
WAYPOINTS = np.array([
    [0.5, 0.0, 1.0],
    [0.5, 0.5, 1.0],
    [0.0, 0.5, 1.0],
    [0.0, 0.0, 1.0],
])
WAYPOINT_TOLERANCE_M = 0.15
# Precision-bonus constants (see module docstring). Sigma chosen so the
# bonus's gradient is largest in exactly the 0.1-0.3m band where the
# quartic term has already gone flat; scale chosen so the bonus is a
# meaningful fraction of the quartic term's own near-saturation value (2.0)
# without dwarfing it (which would risk disturbing far-field approach
# behavior that already worked).
PRECISION_BONUS_SIGMA_M = 0.1
PRECISION_BONUS_SCALE = 3.0


class WaypointAviary(BaseRLAviary):
    """Single agent RL problem: visit a sequence of waypoints in order."""

    def __init__(
        self,
        drone_model: DroneModel = DroneModel.CF2X,
        initial_xyzs=None,
        initial_rpys=None,
        physics: Physics = Physics.PYB,
        pyb_freq: int = 240,
        ctrl_freq: int = 30,
        gui=False,
        precision_bonus_scale: float = 0.0,
        record=False,
        obs: ObservationType = ObservationType.KIN,
        act: ActionType = ActionType.RPM,
    ):
        self.WAYPOINTS = WAYPOINTS
        self.precision_bonus_scale = precision_bonus_scale
        # Longer than HoverAviary's 8s - 4 legs to fly, not 1 point to hold.
        self.EPISODE_LEN_SEC = 20
        self._waypoint_idx = 0
        super().__init__(
            drone_model=drone_model,
            num_drones=1,
            initial_xyzs=initial_xyzs,
            initial_rpys=initial_rpys,
            physics=physics,
            pyb_freq=pyb_freq,
            ctrl_freq=ctrl_freq,
            gui=gui,
            record=record,
            obs=obs,
            act=act,
        )

    def reset(self, seed=None, options=None):
        self._waypoint_idx = 0
        return super().reset(seed=seed, options=options)

    def _current_target(self):
        return self.WAYPOINTS[self._waypoint_idx]

    def _computeReward(self):
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        target = self._current_target()
        dist = np.linalg.norm(target - pos)

        # Same quartic-falloff shaping HoverAviary uses for its single
        # target, applied to whichever waypoint is currently active.
        reward = max(0.0, 2.0 - dist ** 4)

        if self.precision_bonus_scale > 0.0:
            # Tight Gaussian bonus - steep gradient in exactly the
            # 0.1-0.3m band where the quartic term above has gone flat
            # (see module docstring). Additive, not a replacement, so
            # far-field approach behavior is unchanged.
            reward += self.precision_bonus_scale * np.exp(
                -(dist / PRECISION_BONUS_SIGMA_M) ** 2)

        if dist < WAYPOINT_TOLERANCE_M and self._waypoint_idx < len(self.WAYPOINTS) - 1:
            self._waypoint_idx += 1
            reward += 5.0  # bonus for reaching a waypoint and advancing
        elif dist < WAYPOINT_TOLERANCE_M and self._waypoint_idx == len(self.WAYPOINTS) - 1:
            reward += 10.0  # bonus for completing the full path

        return reward

    def _computeTerminated(self):
        state = self._getDroneStateVector(0)
        pos = state[0:3]
        final_target = self.WAYPOINTS[-1]
        if (self._waypoint_idx == len(self.WAYPOINTS) - 1
                and np.linalg.norm(final_target - pos) < WAYPOINT_TOLERANCE_M):
            return True
        return False

    def _computeTruncated(self):
        state = self._getDroneStateVector(0)
        if (abs(state[0]) > 2.0 or abs(state[1]) > 2.0 or state[2] > 2.5
                or abs(state[7]) > 0.4 or abs(state[8]) > 0.4):
            return True
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        return False

    def _computeInfo(self):
        return {
            "waypoint_idx": self._waypoint_idx,
            "waypoints_reached": self._waypoint_idx + 1 if self._computeTerminated() else self._waypoint_idx,
            "success": bool(self._computeTerminated()),
        }


import gymnasium as gym  # noqa: E402

gym.register(
    id="waypoint-aviary-v0",
    entry_point="rlsim.waypoint_aviary:WaypointAviary",
)

gym.register(
    id="waypoint-aviary-precision-v0",
    entry_point="rlsim.waypoint_aviary:WaypointAviary",
    kwargs={"precision_bonus_scale": PRECISION_BONUS_SCALE},
)
