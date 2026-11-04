"""
SO-101 pick-place task (2026-07-30) - the harder second-embodiment target
for the action-latency + world-model-belief + curriculum-DR recipe, after
rlsim/eval_so101_noise_latency.py showed reach is too forgiving (a
quasi-static point-to-move task with 200 steps of slack) for latency to
matter in any literature-grounded range. Pick-place has a genuinely
dynamic component - grasp timing, and a block that moves WITH the arm
once held, unlike reach's stationary target - closer in spirit to the
pendulum's dynamic balance problem.

Built directly on the same vendored SO-101 scene as rlsim/so101_env.py
(assets/so101/scene_so101_y.xml), which already includes 4 real 2.5cm
blocks (obj_blocks.xml, friction 1.5/condim=4 - already tuned for
grippability, not placeholder physics) and a fixed (jointless) bin
(obj_bin.xml) at world pos ~(0.25, -0.12, 0.80).

Scope decisions for v1 (deliberately simple, per this project's standing
"simplest first" pattern - Metaworld reach-v3 before pick-place-v3, this
project's own reach before pick-place):
- ONE active block (body_obj_block_1), randomized (x, y) each episode
  within reach's own already-validated reachable workspace box. The other
  3 blocks are left entirely untouched at their XML-authored default
  positions - not repositioned each episode. This isn't an oversight: the
  existing 90%-success SO101Reach-v0 policy was already trained/evaluated
  with all 4 blocks sitting at these same default positions the whole
  time (SO101ReachEnv's reset_model never touches block qpos), including
  body_obj_block_3's default position (0.25, 0.0, 0.90) which sits INSIDE
  the reach workspace box - and that didn't stop 90% success. Real
  empirical precedent that leaving the other 3 alone is safe, not an
  untested assumption.
- Bin position is fixed (matches the asset's own jointless, hardcoded
  design - randomizing it would need an XML edit, flagged as real future
  work, not done here).
- Reward: two continuous shaping terms only (reach-to-block, block-to-bin
  distance) plus the standard action-magnitude penalty - deliberately NO
  farmable bonus term (e.g. a fixed "gripper closed near block" bonus),
  directly informed by this project's own Milestone 6 barrier-shaping
  jitter-exploit finding: any reward component a policy can farm
  independent of real task progress eventually gets farmed instead of
  solving the task.
- Success is a PHYSICAL check (block settled inside the bin's footprint),
  not a reward-threshold proxy - same discipline this project's Metaworld
  Tier-3 experiments established the hard way (pick-place-v3/door-open-v3:
  reward climbed cleanly, real success stayed near 0%). `grasped` is
  logged as a diagnostic-only field (not reward, not termination) so a
  later failure can be root-caused as "never picked it up" vs. "picked up,
  missed the bin" - defined WITHOUT assuming which direction of the
  gripper actuator's ctrlrange means open vs. closed (never empirically
  checked): block elevated above its resting height AND close to the
  gripper simultaneously, which only happens while actually being carried,
  regardless of the jaw angle's sign convention.
"""

import os

import gymnasium as gym
import numpy as np
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.spaces import Box

_HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_HERE, "..", "assets", "so101", "scene_so101_y.xml")

# qpos[0:28]/qvel[0:24] = 4 free-floating blocks (7 qpos/6 qvel each, in
# worldbody declaration order: block_1, block_2, block_3, block_4).
# qpos[28:34]/qvel[24:30] = the 6 arm joints. Verified directly via
# model.jnt_qposadr/jnt_dofadr (2026-07-30), not assumed - same indices
# so101_env.py's SO101ReachEnv already relies on.
_BLOCK1_QPOS_SLICE = slice(0, 7)
_BLOCK1_QVEL_SLICE = slice(0, 6)
_ARM_QPOS_SLICE = slice(28, 34)
_ARM_QVEL_SLICE = slice(24, 30)

# Reuses SO101ReachEnv's own already-validated reachable workspace box in
# x; y is shifted/narrowed from reach's own [-0.20, 0.10] to stay clear of
# the bin (center (0.25, -0.12), success radius 0.045m - see module
# docstring's "grasped_frac stayed 0.0 everywhere" investigation,
# 2026-07-30). Reach's own box overlapped the bin's success disk entirely
# (~10.6% of its area), so ~10% of episodes spawned the block already
# inside the success zone, gravity-settling into a "success" the arm never
# touched - exactly the observed grasped_frac=0.0-with-nonzero-success_frac
# pattern, confirmed by tracing individual rollouts (5/7 successes
# happened at step 4-7 with distance_to_block still at its spawn value).
# This range keeps ~12cm of bin-center clearance (comfortably outside the
# success radius plus real gripper/block size) while staying inside the
# same region reach already proved reachable (its own y=-0.20 was even
# farther from the bin than this box's nearest edge).
_BLOCK_XY_LOW = np.array([0.20, 0.00])
_BLOCK_XY_HIGH = np.array([0.40, 0.15])
_BLOCK_SPAWN_Z = 0.83  # ~1.75mm above the settled resting height (0.8125)
                        # on the table (top z=0.8, block half-height
                        # 0.0125) - small enough to avoid spawning
                        # inter-penetrated with the table geom (a real
                        # instability risk for free bodies), small drop
                        # under gravity+friction over the first ~10-15
                        # steps, same convention the scene's own authored
                        # block positions (z=0.90 vs. this table) already
                        # rely on.

# Calibration bug fixed 2026-07-30 (found while investigating why
# grasped_frac read 0.0 even with real ~1.7-2.4cm lift attempts happening):
# the lift check used to compare against _BLOCK_SPAWN_Z (0.83), which is
# only ~1.7mm above the true settled resting height - so it silently
# demanded ~3.7cm of real lift instead of the intended/documented 2cm.
# _BLOCK_REST_Z is the actual settled height (measured directly from the
# sim: a block dropped from _BLOCK_SPAWN_Z settles to 0.8129 within ~10
# steps), used as the lift baseline instead.
_BLOCK_REST_Z = 0.8129
_GRASP_LIFT_THRESHOLD_M = 0.02   # block this far above its REST height...
_GRASP_PROXIMITY_M = 0.05        # ...AND this close to the gripper = "grasped"
_BIN_SUCCESS_XY_RADIUS_M = 0.045  # inside the bin's ~0.054 interior wall spacing
_BIN_SUCCESS_Z_MAX_M = 0.06       # generous - settled near the bin floor
_BIN_SUCCESS_VEL_MAX = 0.05       # m/s - "at rest," not still bouncing/sliding

_W_REACH = 1.0
_W_PLACE = 1.0
_W_ACTION = 0.01


class SO101PickPlaceEnv(MujocoEnv):
    metadata = {"render_modes": ["rgb_array", "depth_array"], "render_fps": 100}

    def __init__(self, success_xy_radius=_BIN_SUCCESS_XY_RADIUS_M, **kwargs):
        self._ever_grasped = False  # set before MujocoEnv.__init__, which
                                     # triggers an internal reset_model()
                                     # call that reads/resets this
        self._success_xy_radius = success_xy_radius
        obs_size = 6 + 6 + 3 + 3 + 3 + 3  # arm qpos/qvel, gripper_pos, block_pos, gripper->block, block->bin
        observation_space = Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64)
        MujocoEnv.__init__(
            self,
            SCENE_XML,
            frame_skip=5,
            observation_space=observation_space,
            **kwargs,
        )
        self._gripper_body_id = mujoco_name2id(self.model, "body", "gripper")
        self._block_body_id = mujoco_name2id(self.model, "body", "body_obj_block_1")
        self._bin_body_id = mujoco_name2id(self.model, "body", "body_obj_bin")
        self._tip_site_id = mujoco_name2id(self.model, "site", "gripperframe")

    def _bin_target(self):
        return self.data.xpos[self._bin_body_id].copy() + np.array([0.0, 0.0, 0.02])

    def _get_obs(self):
        arm_qpos = self.data.qpos[_ARM_QPOS_SLICE]
        arm_qvel = self.data.qvel[_ARM_QVEL_SLICE]
        gripper_pos = self.data.xpos[self._gripper_body_id].copy()
        block_pos = self.data.xpos[self._block_body_id].copy()
        reach_delta = block_pos - gripper_pos
        place_delta = self._bin_target() - block_pos
        return np.concatenate([arm_qpos, arm_qvel, gripper_pos, block_pos, reach_delta, place_delta])

    def step(self, action):
        self.do_simulation(action, self.frame_skip)

        gripper_pos = self.data.xpos[self._gripper_body_id]
        block_pos = self.data.xpos[self._block_body_id]
        block_vel = self.data.qvel[_BLOCK1_QVEL_SLICE][:3]  # linear part only
        bin_pos = self.data.xpos[self._bin_body_id]
        bin_target = self._bin_target()

        dist_reach = np.linalg.norm(gripper_pos - block_pos)
        dist_place = np.linalg.norm(block_pos - bin_target)

        reward = (
            -_W_REACH * dist_reach
            - _W_PLACE * dist_place
            - _W_ACTION * np.sum(np.square(action))
        )

        # 2026-11-05: proximity measured from the fingertip site, not the gripper body ~10 cm behind it: a block held
        # in the jaws is 8-10 cm from the body, so a real grasp (scripted demos lift it 10-17 cm) never counted.
        dist_tip = np.linalg.norm(self.data.site_xpos[self._tip_site_id] - block_pos)
        grasped = bool(
            (block_pos[2] - _BLOCK_REST_Z) > _GRASP_LIFT_THRESHOLD_M
            and dist_tip < _GRASP_PROXIMITY_M
        )
        self._ever_grasped = self._ever_grasped or grasped

        xy_offset = np.linalg.norm(block_pos[:2] - bin_pos[:2])
        z_offset = block_pos[2] - bin_pos[2]
        settled = bool(np.linalg.norm(block_vel) < _BIN_SUCCESS_VEL_MAX)
        # Gated on _ever_grasped (2026-07-30, Milav's catch): the bin's
        # ~3cm wall blocks a smooth horizontal slide, but nothing before
        # this stopped a single strike/knock from launching the block over
        # the rim in one ballistic hop - reward-equivalent to a real carry
        # despite never requiring a sustained hold, which would undermine
        # the whole reason this task was chosen over reach (grasp-timing
        # sensitivity to control delay). Requiring the episode to have
        # registered a real grasp at some point closes that path
        # structurally rather than hoping training doesn't find it.
        success = bool(
            xy_offset < self._success_xy_radius
            and 0.0 <= z_offset < _BIN_SUCCESS_Z_MAX_M
            and settled
            and self._ever_grasped
        )

        terminated = success
        info = {
            "distance_to_block": float(dist_reach),
            "distance_to_bin": float(dist_place),
            "grasped": grasped,
            "success": success,
        }

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, info

    def reset_model(self):
        self._ever_grasped = False
        qpos = self.init_qpos.copy()
        qvel = np.zeros_like(self.init_qvel)

        xy = self.np_random.uniform(_BLOCK_XY_LOW, _BLOCK_XY_HIGH)
        qpos[_BLOCK1_QPOS_SLICE][:3] = np.array([xy[0], xy[1], _BLOCK_SPAWN_Z])
        qpos[_BLOCK1_QPOS_SLICE][3:7] = np.array([1.0, 0.0, 0.0, 0.0])  # identity quat

        self.set_state(qpos, qvel)
        mujoco_forward(self.model, self.data)
        return self._get_obs()


def mujoco_name2id(model, obj_type, name):
    import mujoco
    type_map = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE}
    return mujoco.mj_name2id(model, type_map[obj_type], name)


def mujoco_forward(model, data):
    import mujoco
    mujoco.mj_forward(model, data)


gym.register(
    id="SO101PickPlace-v0",
    entry_point="rlsim.so101_pickplace_env:SO101PickPlaceEnv",
    max_episode_steps=400,
)

# 2026-07-30: v0's flat-policy latency comparison showed no statistically
# real effect (pooled z=1.0-1.44, well short of significance; the
# "worst corner" wasn't even stable across two checkpoints; grasped_frac's
# latency effect flipped sign between them) - traced to two possible
# sources of slack: episode length (400 steps vs. a median ~56-60-step
# completion time, ~7x headroom) and bin-entry tolerance (successful
# placements already landed moderately close to the xy/z/velocity limits,
# but not tight). This variant cuts ONLY episode length (400->150, ~2.5x
# median rather than 400's ~7x) and the xy success radius (0.045->0.035,
# a modest trim given the spatial margin was already smaller than the
# time margin) - z-band and velocity threshold deliberately left
# unchanged, so any effect found can be attributed to these two specific
# changes and not a third simultaneous confound.
gym.register(
    id="SO101PickPlaceTight-v0",
    entry_point="rlsim.so101_pickplace_env:SO101PickPlaceEnv",
    max_episode_steps=150,
    kwargs={"success_xy_radius": 0.035},
)
