"""
Reimplementation (not a port - IsaacGym-locked upstream can't run on this
AMD GPU) of the reward-shaping technique from Safe-RL-IISc/barrier_shaping
("Barrier Functions Inspired Reward Shaping for RL", ICRA 2024), read
directly from env/anymal.py's compute_anymal_reward (the `use_bf` config
path used for Anymal and Arm, not for Ant/Humanoid there).

Technique: for each actuated joint with limits [l, h], define a smooth
barrier function

    B(pos) = 1 - exp(beta*(pos-h)) - exp(beta*(l-pos))

which is close to 1 well inside the limits and collapses as pos approaches
either bound. Its time derivative

    Bdot(pos, vel) = beta*vel*(exp(beta*(l-pos)) - exp(beta*(pos-h)))

is positive when velocity points away from whichever bound is closer, and
negative when heading into it. The shaping reward is

    rew_bf = A * sum_joints(B + Bdot)

which is exactly the standard CBF forward-invariance condition
Bdot + alpha*B >= 0 (alpha folded into using the same gain A on both terms),
used as a *soft reward signal* the policy learns from rather than a hard
QP safety filter applied at inference time (contrast with the CBF-safety-
filter framing in references/rl-locomotion-cbf, which turned out not to be
a real working implementation - see RESEARCH-GOAL.md).

Upstream used A=0.1269, beta=11 for both Anymal and Arm.
"""

import gymnasium as gym
import numpy as np


def barrier_terms(pos, vel, l, h, beta):
    """B, Bdot, and dB/dq (== Bdot/vel, needed by the hard-filter variant
    in hard_barrier_filter.py) for the same smooth per-joint barrier used
    throughout this module. Factored out so the soft (reward-shaping) and
    hard (action-filtering) variants share one definition - they must be
    testing the exact same barrier, not two subtly different ones.
    """
    exp_pos_minus_h = np.exp(beta * (pos - h))
    exp_l_minus_pos = np.exp(beta * (l - pos))
    B = 1.0 - (exp_pos_minus_h + exp_l_minus_pos)
    dBdq = beta * (exp_l_minus_pos - exp_pos_minus_h)
    Bdot = vel * dBdq
    return B, Bdot, dBdq


class BarrierShapingWrapper(gym.Wrapper):
    def __init__(self, env, A=0.1269, beta=11.0, joint_indices=None):
        super().__init__(env)
        model = env.unwrapped.model

        if joint_indices is None:
            # Auto-detect actuated joints with a real (non-degenerate) range.
            # MuJoCo's free/root joint reports jnt_range == [0, 0] ("not
            # limited"), which is what we skip here.
            joint_indices = [
                i for i in range(model.jnt_range.shape[0])
                if model.jnt_range[i, 1] > model.jnt_range[i, 0]
            ]
        self.joint_indices = np.array(joint_indices)
        self.l = model.jnt_range[self.joint_indices, 0].astype(np.float64)
        self.h = model.jnt_range[self.joint_indices, 1].astype(np.float64)

        # qpos/qvel address of each joint (jnt_qposadr/jnt_dofadr - for
        # hinge/slide joints these are single-DOF, one qpos and one qvel
        # entry per joint, which holds for all the joints we keep above).
        self.qpos_adr = model.jnt_qposadr[self.joint_indices]
        self.qvel_adr = model.jnt_dofadr[self.joint_indices]

        self.A = A
        self.beta = beta

    def _barrier_reward(self):
        data = self.env.unwrapped.data
        pos = data.qpos[self.qpos_adr]
        vel = data.qvel[self.qvel_adr]
        B, Bdot, _ = barrier_terms(pos, vel, self.l, self.h, self.beta)
        return self.A * float(np.sum(B + Bdot))

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        rew_bf = self._barrier_reward()
        info["reward_task"] = reward
        info["reward_bf"] = rew_bf
        return obs, reward + rew_bf, terminated, truncated, info
