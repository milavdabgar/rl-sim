"""
Hard, closed-form discrete-time CBF safety filter - the comparison arm for
Milestone 6's finding that `BarrierShapingWrapper`'s soft reward-shaping
term gets exploited via high-frequency joint jitter instead of producing
real locomotion (see RESEARCH-GOAL.md). Adapts the *technique* from
CBF-RL: Safety Filtering Reinforcement Learning in Training with Control
Barrier Functions (Yang, Werner, de Sa, Ames; arXiv:2510.14959, Oct 2025) -
not its code (that repo's `UnifiedNavigationEnv` is a 2D point-robot task,
not a legged one; only the filtering technique is reused here, applied to
our own Ant-v5/barrier_shaping.py joint-limit barrier).

CBF-RL's own closed-form filter (its Eq. 20-21) projects a *velocity-space*
control input v onto the halfspace {v : a^T v >= b} where a = grad_q h(q),
b = -alpha*h(q):

    v_safe = v_policy                                   if a.v_policy >= b
             v_policy + (b - a.v_policy) * a / ||a||^2   otherwise

For our per-joint barrier, h(q) is a scalar function of ONE joint's
position (a is a scalar, not a vector), so this degenerates to the
simpler 1-D case: v_safe = b/a when violated (solve a*v_safe = b
directly) - the same minimal, boundary-projecting correction, just
without needing the general vector-norm formula.

The remaining gap: CBF-RL's v is a reduced-order velocity command with an
assumed control-affine structure (q_dot ~= f(q) + g(q)v), directly
liftable to the real robot via a hand-designed "control interface". Ant-v5
is torque-controlled (action == data.ctrl, scaled internally by
actuator_gear) - there's no such reduced-order velocity input available
off the shelf. This wrapper instead MEASURES the real local sensitivity
of each constrained joint's acceleration to its own ctrl entry, via
`mujoco.mj_forward` (computes qacc from the *current* qpos/qvel without
integrating time - a genuinely read-only trial evaluation, verified via
its own docstring: "same as mj_step but do not integrate in time"), then
solves the same boundary-projection algebra in ACTION space instead of
velocity space:

  1. predicted_vel_next = qvel + qacc(ctrl=action)*dt        (one trial)
  2. if a*predicted_vel_next >= b: keep action unmodified (safe)
  3. else: perturb ctrl[k] by +delta, re-run mj_forward, measure the real
     local sensitivity g_k = d(qacc[dof_k])/d(ctrl[k]) at this exact
     state (a genuine finite-difference measurement of the true coupled
     dynamics, not an idealized decoupled/linear model)
  4. solve for the ctrl[k] that makes predicted_vel_next hit the boundary
     exactly (a*v_safe = b), clip to the actuator's ctrlrange

This is a real hard filter - it can refuse/correct an unsafe action
before it's ever applied - not a reward-shaping heuristic the policy can
learn to game.
"""

import gymnasium as gym
import mujoco
import numpy as np

from rlsim.barrier_shaping import barrier_terms


class HardBarrierFilterWrapper(gym.Wrapper):
    """Hard action-space CBF safety filter for MuJoCo joint-limit barriers.

    Parameters
    ----------
    alpha : float
        Class-K gain in the CBF condition Bdot + alpha*B >= 0. Defaults to
        1.0 to match BarrierShapingWrapper's soft-shaping term, which folds
        alpha=1 into using the same coefficient A on both the B and Bdot
        terms (rew_bf = A*(B+Bdot)) - keeping this the same across both
        variants is what makes the comparison apples-to-apples.
    apply_reward_penalty : bool
        If True, ALSO adds the same soft reward-shaping term on top of the
        hard filter (the "hard-filter+reward"/"cbf" condition, matching
        CBF-RL demo repo's train_cbf.sh, as opposed to train_filter_only.sh).
        Computed from the actually-applied (post-filter) action's real
        resulting Bdot, not the pre-filter nominal action.
    ctrl_perturb : float
        Finite-difference step used to measure the local action->qacc
        sensitivity for a violated joint. Small relative to the actuator's
        ctrlrange.
    """

    def __init__(self, env, A=0.1269, beta=11.0, alpha=1.0,
                 joint_indices=None, apply_reward_penalty=False,
                 ctrl_perturb=1e-3):
        super().__init__(env)
        model = env.unwrapped.model

        if joint_indices is None:
            joint_indices = [
                i for i in range(model.jnt_range.shape[0])
                if model.jnt_range[i, 1] > model.jnt_range[i, 0]
            ]
        self.joint_indices = np.array(joint_indices)
        self.l = model.jnt_range[self.joint_indices, 0].astype(np.float64)
        self.h = model.jnt_range[self.joint_indices, 1].astype(np.float64)
        self.qpos_adr = model.jnt_qposadr[self.joint_indices]
        self.qvel_adr = model.jnt_dofadr[self.joint_indices]

        # Map each barrier joint to its actuator (assumes one actuator per
        # actuated joint, true for Ant-v5/Humanoid-v5's direct-drive
        # torque motors - `actuator_trnid[:, 0]` is the transmission
        # target joint id for each actuator).
        actuator_joint_id = model.actuator_trnid[:, 0]
        self.actuator_idx = np.array([
            int(np.where(actuator_joint_id == j)[0][0]) for j in self.joint_indices
        ])

        self.A = A
        self.beta = beta
        self.alpha = alpha
        self.apply_reward_penalty = apply_reward_penalty
        self.ctrl_perturb = ctrl_perturb
        self.dt = env.unwrapped.dt

        self.ctrlrange_low = model.actuator_ctrlrange[self.actuator_idx, 0]
        self.ctrlrange_high = model.actuator_ctrlrange[self.actuator_idx, 1]

        # Exposed for logging/analysis - how often and how much the hard
        # filter actually had to intervene (CBF-RL reports an analogous
        # "safety filter activation" statistic).
        self.last_filter_active = np.zeros(len(self.joint_indices), dtype=bool)
        self.last_correction_norm = 0.0

    def _filter_action(self, action):
        data = self.env.unwrapped.data
        model = self.env.unwrapped.model

        pos = data.qpos[self.qpos_adr].copy()
        vel = data.qvel[self.qvel_adr].copy()
        _, _, dBdq = barrier_terms(pos, vel, self.l, self.h, self.beta)
        B = 1.0 - np.exp(self.beta * (pos - self.h)) - np.exp(self.beta * (self.l - pos))

        a_coef = dBdq  # scalar CBF gradient term per joint
        b_coef = -self.alpha * B

        filtered = action.copy().astype(np.float64)
        active = np.zeros(len(self.joint_indices), dtype=bool)

        # Read-only trial: mj_forward computes qacc from the CURRENT
        # qpos/qvel given a candidate ctrl, without integrating state -
        # safe to call repeatedly before the real step.
        data.ctrl[:] = 0.0
        data.ctrl[self.actuator_idx] = action[self.actuator_idx] if action.shape[0] == model.nu else action
        mujoco.mj_forward(model, data)
        qacc_nominal = data.qacc[self.qvel_adr].copy()
        predicted_vel_next = vel + qacc_nominal * self.dt

        violated = a_coef * predicted_vel_next < b_coef
        for i in np.where(violated)[0]:
            act_i = self.actuator_idx[i]
            # Finite-difference the real local sensitivity of this joint's
            # acceleration to its OWN ctrl entry, at this exact state
            # (measures the true coupled dynamics, not an idealized model).
            perturbed_ctrl = data.ctrl.copy()
            perturbed_ctrl[act_i] += self.ctrl_perturb
            data.ctrl[:] = perturbed_ctrl
            mujoco.mj_forward(model, data)
            qacc_perturbed = data.qacc[self.qvel_adr[i]]
            g_i = (qacc_perturbed - qacc_nominal[i]) / self.ctrl_perturb

            if abs(g_i) < 1e-8:
                continue  # this joint's ctrl has ~no local effect - leave as-is

            v_safe = b_coef[i] / a_coef[i]  # boundary-projection target (Eq. 20/21 analog)
            required_delta_qacc = (v_safe - predicted_vel_next[i]) / self.dt
            ctrl_correction = required_delta_qacc / g_i
            new_ctrl = filtered[act_i] + ctrl_correction
            filtered[act_i] = np.clip(
                new_ctrl, self.ctrlrange_low[i], self.ctrlrange_high[i])
            active[i] = True

        # Restore ctrl to the (possibly corrected) action before the real
        # step - do_simulation() overwrites data.ctrl again anyway, this
        # just avoids leaving the trial's perturbed value lying around.
        data.ctrl[:] = 0.0
        self.last_filter_active = active
        self.last_correction_norm = float(np.linalg.norm(filtered - action))
        return filtered

    def step(self, action):
        filtered_action = self._filter_action(np.asarray(action, dtype=np.float64))
        obs, reward, terminated, truncated, info = self.env.step(filtered_action)

        info["filter_active_count"] = int(self.last_filter_active.sum())
        info["filter_correction_norm"] = self.last_correction_norm
        info["reward_task"] = reward

        if self.apply_reward_penalty:
            data = self.env.unwrapped.data
            pos = data.qpos[self.qpos_adr]
            vel = data.qvel[self.qvel_adr]
            B, Bdot, _ = barrier_terms(pos, vel, self.l, self.h, self.beta)
            rew_bf = self.A * float(np.sum(B + Bdot))
            info["reward_bf"] = rew_bf
            reward = reward + rew_bf

        return obs, reward, terminated, truncated, info
