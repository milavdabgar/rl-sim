"""
SO-101 arm reaching task (Stage 2 prep) built directly on the MuJoCo model
originally from EE5108-DigitalTwins/lerobot_mujoco_sim (a fork of
jeongeun980906/lerobot-mujoco-tutorial, itself vendoring
TheRobotStudio/SO-ARM100's real hardware model). The `asset/` tree from
that repo is vendored into `assets/so101/` in THIS repo (tracked in git,
unlike `references/`, which is gitignored) specifically because this file
depends on it at runtime - see README.md.

Not using that repo's own `mujoco_env.y_env.SimpleEnv` / training pipeline
directly: SimpleEnv unconditionally initializes a GLFW window even in
"headless" configurations, and this machine has neither libosmesa6 nor
Xvfb available (no sudo to install either) to fake a display. The asset
(the actual arm model) is real and loads correctly with plain mujoco
though, so this builds a minimal, standard gymnasium.Env directly on top
of it instead - same pattern as every other custom-env integration in
this project (Ant barrier-shaping, MAML's ported envs).

Task: move the gripper to a randomly-placed target (a mocap body already
present in the scene, repositioned each episode - not requiring any XML
changes). The scene also has pick-and-place objects (blocks + bin) for a
harder task later; this is deliberately the simplest first SO-101 result,
mirroring how Metaworld's reach-v3 was this project's first-ever
manipulation milestone before pick-place/door-open/button-press.
"""

import os

import gymnasium as gym
import numpy as np
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.spaces import Box

_HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_HERE, "..", "assets", "so101", "scene_so101_y.xml")

# From references/lerobot_mujoco_sim/asset/scene_so101_y.xml - the 6 arm
# joints occupy qpos[28:34]/qvel[24:30] (the preceding indices are 4
# free-floating pick-and-place blocks' pose DOFs, 7 qpos/6 qvel each).
_ARM_QPOS_SLICE = slice(28, 34)
_ARM_QVEL_SLICE = slice(24, 30)

# Workspace box the target is randomized within each episode - centered on
# the scene's authored nominal target position [0.35, -0.1, 0.95], sized to
# stay within the arm's reachable volume without touching the table/blocks.
_TARGET_LOW = np.array([0.20, -0.20, 0.85])
_TARGET_HIGH = np.array([0.40, 0.10, 1.05])


class SO101ReachEnv(MujocoEnv):
    metadata = {"render_modes": ["rgb_array", "depth_array"], "render_fps": 100}

    def __init__(self, **kwargs):
        obs_size = 6 + 6 + 3 + 3 + 3  # arm qpos, qvel, gripper pos, target pos, delta
        observation_space = Box(low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float64)
        MujocoEnv.__init__(
            self,
            SCENE_XML,
            frame_skip=5,
            observation_space=observation_space,
            **kwargs,
        )
        self._gripper_body_id = mujoco_name2id(self.model, "body", "gripper")
        self._target_mocap_id = self.model.body_mocapid[
            mujoco_name2id(self.model, "body", "target")
        ]

    def _get_obs(self):
        arm_qpos = self.data.qpos[_ARM_QPOS_SLICE]
        arm_qvel = self.data.qvel[_ARM_QVEL_SLICE]
        gripper_pos = self.data.xpos[self._gripper_body_id].copy()
        target_pos = self.data.mocap_pos[self._target_mocap_id].copy()
        delta = target_pos - gripper_pos
        return np.concatenate([arm_qpos, arm_qvel, gripper_pos, target_pos, delta])

    def step(self, action):
        # action_space (set by MujocoEnv._set_action_space()) already
        # matches actuator_ctrlrange directly - no separate [-1,1]
        # normalization layer, matching this project's other MuJoCo envs
        # (Ant, HalfCheetah) rather than rescaling a declared-but-unused
        # normalized range.
        self.do_simulation(action, self.frame_skip)

        gripper_pos = self.data.xpos[self._gripper_body_id]
        target_pos = self.data.mocap_pos[self._target_mocap_id]
        dist = np.linalg.norm(gripper_pos - target_pos)

        reward = -dist - 0.01 * np.sum(np.square(action))
        terminated = bool(dist < 0.02)
        info = {"distance": dist, "success": terminated}

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, info

    def reset_model(self):
        qpos = self.init_qpos.copy()
        qvel = np.zeros_like(self.init_qvel)
        self.set_state(qpos, qvel)

        target_pos = self.np_random.uniform(_TARGET_LOW, _TARGET_HIGH)
        self.data.mocap_pos[self._target_mocap_id] = target_pos
        mujoco_forward(self.model, self.data)

        return self._get_obs()


def mujoco_name2id(model, obj_type, name):
    import mujoco
    type_map = {"body": mujoco.mjtObj.mjOBJ_BODY}
    return mujoco.mj_name2id(model, type_map[obj_type], name)


def mujoco_forward(model, data):
    import mujoco
    mujoco.mj_forward(model, data)


gym.register(
    id="SO101Reach-v0",
    entry_point="rlsim.so101_env:SO101ReachEnv",
    max_episode_steps=200,
)
