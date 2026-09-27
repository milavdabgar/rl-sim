"""Registers Isaac-Velocity-Flat-AiNex-v0: a walking task for the real
Hiwonder AiNex 24-DOF humanoid (Neel's SSIP project), built by adapting Isaac
Lab's own proven H1 flat-terrain velocity-tracking config (reward/observation
/termination term DEFINITIONS reused unchanged from
isaaclab_tasks.manager_based.locomotion.velocity -- these are tested,
NVIDIA-tuned logic; only the robot asset and joint/body name patterns are
AiNex-specific). Deliberate choice given the time budget: adapting a proven
template is both faster and lower-risk than inventing new reward math.

HONEST SCOPE NOTE: PD actuator gains below (stiffness/damping) are reasonable
defaults for small hobby serial-bus servos (Hiwonder's actual servos are
~15-20 kg-cm / ~1.5-2 Nm stall torque), NOT calibrated against AiNex's real
servo response curves. Reward weights and velocity-command ranges are
inherited from H1 (an adult-scale industrial humanoid) unchanged except where
noted -- AiNex's much smaller scale/mass almost certainly needs retuning
before this produces a good walking gait. This gets the STRUCTURE right
(env runs, policy trains, reward moves) -- treat any resulting checkpoint as
a starting point for iteration, not a finished result.

Zero modifications to vendored IsaacLab source.
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    _registered = True

    import os
    import math
    import torch
    import gymnasium as gym
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.configclass import configclass  # submodule path: works on Isaac Lab 2.x and 3.x (lazy pkg attr can resolve to the module)
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.actuators import ImplicitActuatorCfg

    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import FrameTransformerCfg
    from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
    from isaaclab.sim.schemas.schemas_cfg import (
        CollisionPropertiesCfg,
        MassPropertiesCfg,
        RigidBodyPropertiesCfg,
    )
    from isaaclab.sim.spawners.shapes.shapes_cfg import CuboidCfg
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
        LocomotionVelocityRoughEnvCfg,
        RewardsCfg,
    )

    ainex_usd = os.path.expanduser(
        "~/code/rl-sim/references/ainex-robot-code/bridge/generated/ainex_stable.usd"
    )

    # Stage 4 (jump/bend-down) starting point (2026-09-13): AiNex's walk/run is validated
    # solid (Stage 1b/2 done, see HUMANOID_CURRICULUM.md); LeRobot's Stage 1b is accepted as
    # "good enough for now" (0.0000 fall rate throughout, tracks velocity, just a reward-style
    # gap to AiNex that 9 distinct interventions couldn't close) rather than continuing to
    # guess LeRobot reward terms indefinitely -- redirecting effort to the genuinely untouched
    # remaining skills (pick-and-place, jump, bend-down) for both robots, starting with the
    # smaller-scope one: bend-down/crouch only needs a target-height command on the EXISTING
    # working locomotion setup, unlike pick-and-place's much larger scope (gripper, graspable
    # object, different task type). Uses Isaac Lab's own stock, tested `base_height_l2`
    # PATTERN (torch.square(root_z - target) -- see isaaclab/envs/mdp/rewards.py) but written
    # as a custom function since the stock one takes a fixed float target, not a time-varying
    # one; a periodic smooth (cosine) target between standing and crouched height, so the
    # robot must learn to alternate stand<->crouch<->stand, not just crouch permanently.
    # Disabled by default (weight=0.0), additive alongside every existing walking reward
    # (velocity tracking, DR, fall termination all stay active) -- new skills must not come
    # at the expense of the validated walking gait, same principle already applied to
    # LeRobot's leg_gait_phase/gait_feet_* terms.
    def bend_down_height_tracking(
        env,
        asset_cfg: SceneEntityCfg,
        standing_height: float = 0.28,
        crouch_height: float = 0.20,
        period: float = 4.0,
    ):
        asset = env.scene[asset_cfg.name]
        t = env.episode_length_buf.float() * env.step_dt
        blend = 0.5 * (1.0 + torch.cos(2.0 * math.pi * t / period))  # 1.0 at t=0 (standing), 0.0 at half period
        target_h = crouch_height + blend * (standing_height - crouch_height)
        return torch.square(asset.data.root_pos_w[:, 2] - target_h)

    globals()["bend_down_height_tracking"] = bend_down_height_tracking

    # Jump (Stage 5) starting point (2026-09-14): genuinely unaddressed skill -- checked all
    # four reference repos tonight (unitree_rl_gym, legged_gym, TienKung-Lab, humanoid-gym)
    # and found no jump-specific reward pattern in any of them (they're all velocity-
    # tracking locomotion benchmarks). This is original design work, not an adaptation.
    # Two-part design, matching this project's "keep new skills additive, don't touch the
    # validated gait" principle (same as bend_down_height/leg_gait_phase):
    #   1. jump_height_tracking: a periodic root-height target ABOVE standing (unlike
    #      bend-down's target BELOW standing), same cosine-blend structure as
    #      bend_down_height_tracking but with a much shorter period -- a slow oscillation
    #      could be satisfied by just standing on tiptoes without ever leaving the ground,
    #      which wouldn't be a real jump. A fast period demands genuine push-off dynamics.
    #   2. airborne_bonus: directly rewards BOTH feet simultaneously reporting ~zero contact
    #      force, using the same contact_forces sensor already validated for fall-detection
    #      and feet_air_time/feet_slide -- this is the actual "did it leave the ground"
    #      signal that a height target alone can't guarantee (a robot could reach the target
    #      height by leaning/extending without a true flight phase).
    def jump_height_tracking(
        env,
        asset_cfg: SceneEntityCfg,
        standing_height: float = 0.28,
        peak_height: float = 0.34,
        period: float = 1.2,
    ):
        asset = env.scene[asset_cfg.name]
        t = env.episode_length_buf.float() * env.step_dt
        blend = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t / period))  # 0.0 at t=0 (standing), 1.0 at half period (peak)
        target_h = standing_height + blend * (peak_height - standing_height)
        return torch.square(asset.data.root_pos_w[:, 2] - target_h)

    globals()["jump_height_tracking"] = jump_height_tracking

    # REDESIGNED (2026-09-14, after C117/C118/C119): the original binary "both feet fully
    # off the ground" version gave EXACTLY 0.0000 reward for the entire duration of three
    # separate attempts -- including C119, which reset exploration noise to std=1.0 (a
    # fresh network's own default) specifically to test whether low exploration, not reward
    # design, was the blocker. It wasn't: even at full reset noise, airborne stayed at
    # 0.0000 from iteration 1. Root cause is exploration STRUCTURE, not magnitude --
    # independent per-joint Gaussian action noise essentially never produces the
    # COORDINATED, simultaneous multi-joint pattern (both legs extending together) needed
    # for a true liftoff purely by chance, no matter how large each joint's individual
    # variance is. A binary all-or-nothing reward gives PPO nothing to reinforce until that
    # low-probability coordinated event happens at least once. Replaced with a continuous
    # kernel on TOTAL foot force (summed across both feet, normalized by AiNex's own
    # standing weight -- see the C120 fix note below for the real measured scale) -- this
    # gives smooth, always-present
    # gradient signal for PARTIAL unweighting (e.g. crouching to load up, or shifting
    # weight during an attempted push) even before any full airborne moment occurs, the
    # same "continuous beats sparse/binary" lesson already learned from tonight's
    # pick-and-place reward work (object_ee_distance's tanh kernel vs an early
    # threshold-based attempt).
    # weight_force default FIXED (2026-09-14, after C120): the naive static estimate
    # (mass * g = 2.35kg * 9.81 = ~23N) badly underestimated real contact loading -- a
    # direct measurement (standalone diagnostic, real walking rollout) found actual total
    # foot force during normal walking averages ~195N (min 126N, max 368N), roughly 8.5x
    # the static estimate, from PD control and impact dynamics, not just static
    # weight-bearing. At the old 23N scale, tanh saturated to ~1.0 for essentially all
    # normal contact, making the "continuous" reward behave like the very binary/saturated
    # signal it was meant to replace (confirmed: C120 showed EXACTLY 0.0000 throughout,
    # same as the original binary version). Rescaled to the measured baseline.
    # PHASE-GATED (2026-09-14, after C121/C122): the unconditional version above let the
    # robot collect this reward by simply crouching low and STAYING there permanently
    # (bent joints passively reduce ground-reaction force) rather than actually cycling
    # through a jump -- confirmed by direct measurement: root height sat at a constant
    # ~0.14m the entire time (never near either the 0.28 standing or 0.34 peak target), and
    # jump_height's own tracking got steadily WORSE as this reward rose, since the two
    # terms were fighting rather than reinforcing. Gating this reward to only pay out
    # during the "up" half of jump_height_tracking's own cycle (matching its phase/period
    # exactly, reusing the same cosine blend) removes the permanent-crouch loophole: force
    # reduction is now only worth something during the window the robot is ALSO supposed
    # to be near the peak height, so a policy that never leaves a low crouch gets zero
    # credit from this term during the "should be standing/peaking" phase and must
    # actually cycle to collect both rewards.
    def airborne_bonus(
        env,
        sensor_cfg: SceneEntityCfg,
        weight_force: float = 195.0,
        period: float = 1.2,
    ):
        contact_sensor = env.scene.sensors[sensor_cfg.name]
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]  # current step, not history
        total_force = torch.sum(torch.norm(forces, dim=-1), dim=-1)  # both feet summed
        force_reward = 1.0 - torch.tanh(total_force / weight_force)
        t = env.episode_length_buf.float() * env.step_dt
        blend = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t / period))  # matches jump_height_tracking's own phase
        up_phase_gate = (blend > 0.5).float()  # only pays out in the back half of the cycle (near the target peak)
        return force_reward * up_phase_gate

    globals()["airborne_bonus"] = airborne_bonus

    # Jump v2 (2026-09-14): after 9 attempts, jump_height_tracking + airborne_bonus never
    # produced genuine oscillation regardless of reward weight, exploration noise,
    # phase-gating, period, or actuator torque -- all ruled out by direct verification (see
    # HUMANOID_CURRICULUM.md's "FINAL SUMMARY" entry). Researched published quadruped-jump
    # RL work (papers + francescovezzi/quadruped-springs, a working open-source
    # implementation) before guessing further: NONE of them track a fixed-time phase target
    # the way jump_height_tracking did. Instead they track a RUNNING MAXIMUM height gained
    # above standing since the last landing, and reward INCREASES in that maximum -- no
    # timing/phase requirement at all, which is why it doesn't suffer the same
    # near-zero-probability exploration problem as matching an exact height at an exact
    # instant (the standing-only-a-plausible-explanation for why period/torque/noise fixes
    # all failed: none of them address a policy that would need to randomly land on the
    # right height AND the right time simultaneously to ever see a reward gradient).
    #
    # This reward: (1) tracks height above standing, but ONLY credits it while genuinely
    # airborne (both feet unloaded, reusing the same contact-force check as airborne_bonus)
    # -- so standing on tiptoes with feet still planted (the C121/C122 static-crouch
    # reward-hack, and the inverse "stand tall" version of it) earns nothing, since that
    # never satisfies the airborne condition; (2) rewards only the INCREASE in the running
    # per-attempt max, not the max itself, so a robot that reaches a given height once and
    # holds it doesn't collect the reward repeatedly -- it must keep going higher; (3)
    # resets the running max on landing (transition from airborne back to grounded), so
    # this rewards EVERY jump attempt across a long episode, not just a single best one, to
    # fit this project's continuous walking+skill-cycling task structure rather than the
    # published work's single-attempt episodic tasks.
    #
    # Per-env persistent state is kept directly on `env` (this project's own established
    # pattern for stateful reward computation, e.g. the diagnostic trace counters used
    # earlier tonight) since IsaacLab reward terms are otherwise stateless per-call.
    def jump_max_height_reward(
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        standing_height: float = 0.28,
        contact_force_threshold: float = 5.0,
    ):
        asset = env.scene[asset_cfg.name]
        contact_sensor = env.scene.sensors[sensor_cfg.name]

        if not hasattr(env, "_jump_running_max_height"):
            env._jump_running_max_height = torch.zeros(env.num_envs, device=env.device)
            env._jump_was_airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        # zero the running max for envs that just reset (new episode, fresh attempt)
        just_reset = env.episode_length_buf == 0
        env._jump_running_max_height[just_reset] = 0.0
        env._jump_was_airborne[just_reset] = False

        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
        total_force = torch.sum(torch.norm(forces, dim=-1), dim=-1)
        is_airborne = total_force < contact_force_threshold

        height_above_standing = torch.clamp(asset.data.root_pos_w[:, 2] - standing_height, min=0.0)

        # only genuinely-airborne height counts toward the running max -- standing tall
        # with feet still planted contributes nothing, closing the static-posture loophole
        candidate_max = torch.where(is_airborne, height_above_standing, env._jump_running_max_height)
        new_max = torch.maximum(env._jump_running_max_height, candidate_max)
        reward = new_max - env._jump_running_max_height
        env._jump_running_max_height = new_max

        # landing (was airborne, now grounded) resets the running max so the NEXT jump
        # attempt can earn fresh reward instead of only ever needing to beat a lifetime peak
        landed = env._jump_was_airborne & (~is_airborne)
        env._jump_running_max_height[landed] = 0.0
        env._jump_was_airborne = is_airborne.clone()

        return reward

    globals()["jump_max_height_reward"] = jump_max_height_reward

    # Jump v3 (2026-09-15): jump_max_height_reward (v2) was cross-validated on Isaac Lab's
    # own stock Unitree Go2 quadruped (C136) and STILL stayed at exactly 0.0000 across 3000
    # iterations despite Go2 being a real, well-torqued, jump-capable platform -- and
    # combining it with AiNex's already-validated bend-down oscillation as scaffolding
    # (C137/C138) also produced zero signal. This points at a more fundamental issue than
    # platform or scaffolding: v2's reward is GATED on the airborne condition (both feet
    # simultaneously below the contact-force threshold) actually occurring at least once,
    # and independent per-joint action noise apparently essentially never produces that
    # coordinated an event by chance, on any platform tried. This v3 removes the gate
    # entirely: an energy-shaping design (adapted from "End-to-End RL for Torque Based
    # Variable Height Hopping") that rewards UPWARD VERTICAL VELOCITY directly and
    # continuously, with no threshold or airborne requirement at all -- this has a
    # non-zero, non-gated gradient any time the root is moving upward even slightly
    # (including during ordinary gait bounce or the rising half of a bend-down cycle),
    # giving PPO something to climb from the very first iteration rather than needing a
    # rare/never-occurring event to happen first. Squared (energy-like, vz^2) rather than
    # linear so genuinely fast upward pushes are rewarded much more than slow drift,
    # matching the cited paper's own G_e = v^2 formulation.
    def jump_velocity_reward(env, asset_cfg: SceneEntityCfg):
        asset = env.scene[asset_cfg.name]
        vz = asset.data.root_lin_vel_w[:, 2]
        return torch.clamp(vz, min=0.0) ** 2

    globals()["jump_velocity_reward"] = jump_velocity_reward

    # Height-ceiling barrier (2026-09-15, added after C139/C140): jump_velocity_reward on
    # its own produced REAL, dramatic learning for the first time in 13 attempts (rose from
    # ~0 to a peak of 4.5) -- but the robot discovered that violently lurching upward,
    # falling over immediately after, then resetting was a net-positive strategy, since even
    # an uncontrolled lurch registers real upward velocity before the fall. fall_rate
    # collapsed to 1.0 and stayed there. This exact failure mode -- unbounded velocity-
    # seeking without a counterbalancing cap -- is why the cited hopping paper includes its
    # own P_h height-barrier term (P_h = 1 - e^(x-x_d) for x >= x_d, weighted MORE heavily
    # than the velocity reward itself in their own config). Direct port of that formula:
    # zero penalty below the ceiling, exponentially growing penalty above it, bounding how
    # high a "jump" is allowed to go so the policy can't keep exploiting ever-larger,
    # ever-more-destabilizing lurches for ever-larger reward.
    def jump_height_barrier(env, asset_cfg: SceneEntityCfg, height_ceiling: float = 0.40):
        asset = env.scene[asset_cfg.name]
        height = asset.data.root_pos_w[:, 2]
        excess = torch.clamp(height - height_ceiling, min=0.0)
        return torch.where(excess > 0.0, 1.0 - torch.exp(excess), torch.zeros_like(excess))

    globals()["jump_height_barrier"] = jump_height_barrier

    # v4 (2026-09-15, after direct physical diagnosis of C139-C150): standalone rollout
    # diagnostics (diagnose_jump_checkpoint.py / diagnose_jump_trace.py) loading actual
    # trained checkpoints proved that v3's "reckless" regime (weight>=6.0) never achieves
    # genuine free-flight liftoff either -- it's a violent vault/pivot maneuver where the
    # torso rotates up and over while the feet stay planted and pivoting (ankle contact
    # force stays elevated 150-900N throughout the whole ~1m "ascent", vz never decays
    # under gravity as true ballistic flight would, joint angles stay safely within limits
    # throughout so it isn't a joint-limit bug). This generates large genuine root vz
    # (which v3's reward rewards) without ever meeting v2's airborne condition (foot force
    # < 5N), which is why v2 always returned exactly 0.0 even under this extreme maneuver.
    # v4 keeps v3's continuous, ungated vz^2 shaping (needed for a non-zero gradient from
    # iteration 0) but multiplies it by a SOFT, continuous "how airborne am I" factor
    # (exp(-total_foot_force / force_scale)) instead of v2's hard all-or-nothing gate --
    # this gives partial credit for reducing contact force even short of reaching exactly
    # zero (unlike v2, which never fires at all), while specifically penalizing the vault
    # exploit (which keeps contact force HIGH, not low, throughout its "ascent") rather
    # than just bounding peak height (which v139-142's ceiling barrier already tried and
    # found insufficient).
    def jump_velocity_gated_reward(
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        force_scale: float = 50.0,
    ):
        asset = env.scene[asset_cfg.name]
        contact_sensor = env.scene.sensors[sensor_cfg.name]
        vz = asset.data.root_lin_vel_w[:, 2]
        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
        total_force = torch.sum(torch.norm(forces, dim=-1), dim=-1)
        airborne_factor = torch.exp(-total_force / force_scale)
        return torch.clamp(vz, min=0.0) ** 2 * airborne_factor

    globals()["jump_velocity_gated_reward"] = jump_velocity_gated_reward

    # Stage 3 (pick-and-place) reach reward, step 2 of 3 (2026-09-13): direct port of Isaac
    # Lab's own stock lift-task reward (isaaclab_tasks/manager_based/manipulation/lift/mdp/
    # rewards.py:object_ee_distance) -- a tanh-kernel reward on the distance between the
    # gripper and the object, bounded in (0,1], no reward-scale calibration needed unlike
    # the earlier bend-down/gait-clock terms since tanh saturates naturally regardless of
    # this robot's absolute scale.
    def object_ee_distance(
        env,
        std: float,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ):
        obj = env.scene[object_cfg.name]
        ee_frame = env.scene[ee_frame_cfg.name]
        obj_pos_w = obj.data.root_pos_w
        ee_w = ee_frame.data.target_pos_w[:, 0, :]
        distance = torch.norm(obj_pos_w - ee_w, dim=1)
        return 1.0 - torch.tanh(distance / std)

    globals()["object_ee_distance"] = object_ee_distance

    # Stage 3 pick-and-place, round 2 (2026-09-15): after research into how other Isaac Lab
    # stock tasks and published humanoid loco-manipulation work structure this reward (see
    # HUMANOID_CURRICULUM.md), two concrete gaps were found in round 1's object_ee_distance-
    # only design: (1) object_is_lifted/object_goal_distance -- the other two terms in Isaac
    # Lab's own stock 3-term lift reward -- were never added, so there was never any reward
    # for actually picking anything up, only for approaching it; (2) a proximity-gated
    # gripper-closure reward (matching the cabinet task's approach_gripper_handle/
    # grasp_handle pattern -- reward closing the gripper specifically when near the object,
    # not unconditionally) was also missing, so the policy had no direct incentive to ever
    # close the gripper at the right moment. Direct measurement of the actual reward log
    # separately found a third, more fundamental issue (see AiNexPickPlaceRewards' own
    # comment on the joint_deviation_arms override below).
    #
    # object_is_lifted: direct port of Isaac Lab's own stock lift-task reward
    # (isaaclab_tasks/manager_based/manipulation/lift/mdp/rewards.py:object_is_lifted) --
    # a sparse binary reward for the object's world-frame height exceeding a threshold.
    # minimal_height=0.35 chosen from this task's own measured object placement (object
    # resets to z=0.30 resting on its platform; +0.05m is a clear, unambiguous lift, not
    # measurement noise or the object merely settling/bouncing on first contact).
    def object_is_lifted(env, minimal_height: float = 0.35, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
        obj = env.scene[object_cfg.name]
        return torch.where(obj.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)

    globals()["object_is_lifted"] = object_is_lifted

    # gripper_close_near_object: matches Isaac Lab's own cabinet-task pattern (mdp/rewards.py
    # grasp_handle/approach_gripper_handle) of gating a gripper-closure reward on proximity,
    # rather than rewarding gripper closure unconditionally (which would just teach the
    # policy to keep the gripper closed at all times for free reward, unrelated to actually
    # grasping anything). l_gripper's joint range is empirically -1.5 (open) to +1.5
    # (closed) (measured from ainex-robot-code/training/mujoco/arm_poses.py's own named
    # "grippers_open"/"grippers_closed" poses); normalized to [0, 1] "closedness" and
    # multiplied by a hard proximity gate (within 8cm of the object, matching this task's
    # own object_ee_distance kernel scale) so closing the gripper only pays off when doing
    # so could plausibly result in an actual grasp.
    # Round 3 (2026-09-15), after a direct standalone-diagnostic measurement of round 2's
    # own trained checkpoint (diagnose_pickplace_geometry.py) found two concrete issues with
    # this reward's original design, replacing guesses with measured numbers:
    # (1) Z-height alignment between gripper and object was ALREADY excellent (mean 0.021m,
    # p10 0.0019m) throughout the rollout -- never the bottleneck, so gating on full 3D
    # distance was needlessly conflating an already-solved dimension (Z) with the real gap
    # (XY, mean 0.14m). Adapting Isaac Lab's cabinet-task pattern of decomposing a
    # "graspable pose" into separate geometric checks (rather than porting its literal
    # two-fingertip logic, which AiNex's single-DOF gripper has no equivalent frames for),
    # the gate is now XY-distance-only.
    # (2) The measured gripper joint position (mean 0.070, range only -0.084 to +0.231, out
    # of the full -1.5 open to +1.5 closed range) confirmed the joint essentially never
    # moves at all -- and the OLD closedness formula ((pos+1.5)/3.0) gave ~0.5 "closedness"
    # credit even at this near-zero rest position, since rest sits exactly halfway between
    # open and closed. That is free reward for doing nothing, diluting any real incentive to
    # deliberately close. Fixed: closedness now measures genuine movement AWAY from rest
    # TOWARD closed (clamp(pos/1.5, 0, 1)), which is exactly 0.0 at rest and only grows with
    # real closing motion.
    def gripper_close_near_object(
        env,
        xy_threshold: float = 0.10,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["l_gripper"]),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ):
        asset = env.scene[asset_cfg.name]
        obj = env.scene[object_cfg.name]
        ee_frame = env.scene[ee_frame_cfg.name]
        ee_pos = ee_frame.data.target_pos_w[:, 0, :]
        xy_distance = torch.norm(obj.data.root_pos_w[:, :2] - ee_pos[:, :2], dim=1)
        gripper_pos = asset.data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
        closedness = torch.clamp(gripper_pos / 1.5, min=0.0, max=1.0)
        return torch.where(xy_distance < xy_threshold, closedness, torch.zeros_like(closedness))

    globals()["gripper_close_near_object"] = gripper_close_near_object

    AINEX_CFG = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=ainex_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                max_depenetration_velocity=1.0,
            ),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.28),  # AiNex is a small humanoid, ~28cm standing hip height (estimate, not measured)
            joint_pos={".*": 0.0},
        ),
        actuators={
            # effort_limit_sim made explicit (2026-09-14, during jump investigation): was
            # never set here, silently falling back to the imported USD asset's own default
            # (confirmed via direct PhysX introspection earlier tonight to be a real,
            # non-zero 6.0 Nm for AiNex -- unlike LeRobot's exact-zero asset-conversion bug,
            # this one isn't broken, just implicit). Also needed for Hydra overridability:
            # IsaacLab's config-application step enforces strict type matching, and a field
            # left at its dataclass default of None cannot be overridden with a float via
            # Hydra CLI overrides (confirmed: a plain override attempt raised "Expected:
            # NoneType, Received: float"). Setting it explicitly to the same 6.0 Nm changes
            # no existing validated behavior, only makes it overridable going forward.
            "all_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=20.0,
                damping=1.0,
                effort_limit_sim=6.0,
            ),
        },
    )

    @configclass
    class AiNexRewards(RewardsCfg):
        termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
        lin_vel_z_l2 = None
        track_lin_vel_xy_exp = RewTerm(
            func=mdp.track_lin_vel_xy_yaw_frame_exp,
            weight=1.0,
            params={"command_name": "base_velocity", "std": 0.5},
        )
        track_ang_vel_z_exp = RewTerm(
            func=mdp.track_ang_vel_z_world_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
        )
        feet_air_time = RewTerm(
            func=mdp.feet_air_time_positive_biped,
            weight=0.25,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ank_roll_link"),
                "threshold": 0.2,  # shorter than H1's 0.4s -- AiNex's legs/stride are much smaller
            },
        )
        feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.25,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ank_roll_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*ank_roll_link"),
            },
        )
        dof_pos_limits = RewTerm(
            func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*ank_.*")}
        )
        joint_deviation_hip = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*hip_yaw", ".*hip_roll"])},
        )
        joint_deviation_arms = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*sho_.*", ".*el_.*", ".*gripper"])},
        )
        joint_deviation_head = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["head_.*"])},
        )
        # Disabled by default (weight=0.0) -- Stage 4 (bend-down) starting point, only active
        # when a curriculum experiment explicitly overrides the weight. See the function
        # definition above for full rationale.
        bend_down_height = RewTerm(
            func=bend_down_height_tracking,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Disabled by default (weight=0.0) -- Stage 5 (jump) starting point, only active
        # when a curriculum experiment explicitly overrides the weight. See the function
        # definitions above for full rationale.
        jump_height = RewTerm(
            func=jump_height_tracking,
            weight=0.0,
            # period made an explicit params-dict entry (not just a Python default arg) so
            # it's Hydra-overridable the normal way, matching object_ee_distance's std --
            # a plain override (without Hydra's "+" prefix) fails with a KeyError deep in
            # IsaacLab's own config-application step for any key that isn't already an
            # explicit dict entry, even if Hydra's own CLI parsing accepts "+" to add it.
            params={"asset_cfg": SceneEntityCfg("robot"), "period": 1.2},
        )
        airborne = RewTerm(
            func=airborne_bonus,
            weight=0.0,
            # period explicit for the same Hydra-overridability reason as jump_height's own
            # (see that RewTerm's comment) -- keep these two in sync if either is overridden.
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ank_roll_link"),
                "period": 1.2,
            },
        )
        # Disabled by default (weight=0.0) -- see jump_max_height_reward's own comment for
        # the full rationale (replaces jump_height/airborne's phase-locked approach with a
        # running-max-height, no-timing-required design after researching published
        # quadruped-jump RL work). standing_height/contact_force_threshold made explicit
        # params-dict entries (not Python defaults) for the same Hydra-overridability
        # reason established during the earlier period-override crashes tonight.
        jump_max_height = RewTerm(
            func=jump_max_height_reward,
            weight=0.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ank_roll_link"),
                "standing_height": 0.28,
                "contact_force_threshold": 5.0,
            },
        )
        # Disabled by default (weight=0.0) -- see jump_velocity_reward's own comment for
        # the full rationale (v3: continuous, ungated vertical-velocity reward, after v2's
        # airborne-gated design stayed at exactly zero on both AiNex and a cross-check on
        # Isaac Lab's own stock Go2 quadruped).
        jump_velocity = RewTerm(
            func=jump_velocity_reward,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Disabled by default (weight=0.0) -- see jump_height_barrier's own comment. Meant
        # to be used ALONGSIDE jump_velocity, not instead of it, once velocity-seeking is
        # active -- weight should generally exceed jump_velocity's own to keep the balance
        # tilted toward "controlled" rather than "reckless".
        jump_ceiling = RewTerm(
            func=jump_height_barrier,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "height_ceiling": 0.40},
        )
        # Disabled by default (weight=0.0) -- see jump_velocity_gated_reward's own comment
        # (v4: soft contact-force-based airborne multiplier, added after direct physical
        # diagnostics proved v3's "reckless" regime is a vault/pivot exploit that keeps
        # foot contact force elevated throughout, not genuine free-flight liftoff).
        # force_scale=50.0: airborne_factor = exp(-force/50) is already down to ~0.05 at
        # the ~150N minimum contact force observed throughout the vault maneuver (and
        # during ordinary standing/walking stance, which the diagnostics showed sits in
        # the same 150-900N range) -- so the vault exploit gets almost no credit despite
        # its large vz. The factor only approaches 1.0 when force is genuinely near zero
        # (true liftoff), which per the diagnostics has never yet been observed but is
        # exactly the physical state this term is meant to reward if the robot ever finds it.
        jump_velocity_gated = RewTerm(
            func=jump_velocity_gated_reward,
            weight=0.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ank_roll_link"),
                "force_scale": 50.0,
            },
        )

    @configclass
    class AiNexFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
        rewards: AiNexRewards = AiNexRewards()

        def __post_init__(self):
            super().__post_init__()
            self.scene.robot = AINEX_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
            self.scene.height_scanner = None
            self.observations.policy.height_scan = None
            self.curriculum.terrain_levels = None

            # Randomization -- keep mass DR (unlike H1's config, which disables it):
            # AiNex's URDF-derived mass values are unvalidated against the real
            # robot, and the real build will carry payload (camera, IMU, Pi 5)
            # not modeled here -- DR compensates for that uncertainty, not just
            # motor/battery wear.
            self.events.push_robot = None
            self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="body_link")
            # BUG FIX (2026-09-10): retargeting asset_cfg to body_link (above)
            # was done, but H1's own absolute mass_distribution_params/
            # operation were never adapted -- inherited as operation="add",
            # range (-5.0, 5.0) kg, sized for H1's adult-humanoid scale.
            # AiNex's entire body_link is only 0.743 kg (total robot mass
            # 2.35 kg, confirmed by direct USD inspection) -- that range let
            # training sample anywhere from near-massless (clamped near 0)
            # to 6x the robot's whole real mass on the torso alone, a far
            # bigger and more uncontrolled disturbance than the payload-
            # uncertainty compensation this was meant to model. Switched to
            # a scale-based range matching the pattern already used
            # elsewhere tonight (pendulum/SO-101 DR variants).
            self.events.add_base_mass.params["operation"] = "scale"
            self.events.add_base_mass.params["mass_distribution_params"] = (0.7, 1.5)
            self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
            self.events.base_external_force_torque.params["asset_cfg"].body_names = ["body_link"]
            self.events.reset_base.params = {
                "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-3.14, 3.14)},
                "velocity_range": {
                    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
                },
            }
            self.events.base_com = None

            self.rewards.undesired_contacts = None
            self.rewards.flat_orientation_l2.weight = -1.0
            self.rewards.dof_torques_l2.weight = 0.0
            self.rewards.action_rate_l2.weight = -0.005
            self.rewards.dof_acc_l2.weight = -1.25e-7

            # AiNex is much smaller/slower than H1 -- lower velocity targets
            self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.3)
            self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
            self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)

            self.terminations.base_contact.params["sensor_cfg"].body_names = "body_link"

    globals()["AiNexFlatEnvCfg"] = AiNexFlatEnvCfg

    # PREVENTIVE FIX (2026-09-14): AiNex uses the exact same stock H1FlatPPORunnerCfg as
    # LeRobot did before tonight's third bug fix -- its default noise_std_type="scalar"
    # makes the policy's action-distribution std an unconstrained raw nn.Parameter with no
    # positivity guarantee, which caused LeRobot's deterministic "normal expects all
    # elements of std >= 0.0" crash (see lerobot_humanoid_register.py, confirmed via exact
    # byte-identical crash reproduction and fixed by switching to the "log" parameterization,
    # std=exp(log_std), mathematically always positive). AiNex hasn't hit this crash in 79
    # completed campaign experiments, but it's the same latent landmine, not a different
    # robot-specific risk -- applying the same proven fix preventively rather than waiting
    # for AiNex to eventually hit it too.
    from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.agents.rsl_rl_ppo_cfg import (
        H1FlatPPORunnerCfg,
    )

    @configclass
    class AiNexPPORunnerCfg(H1FlatPPORunnerCfg):
        def __post_init__(self):
            super().__post_init__()
            self.policy.noise_std_type = "log"

    globals()["AiNexPPORunnerCfg"] = AiNexPPORunnerCfg

    gym.register(
        id="Isaac-Velocity-Flat-AiNex-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:AiNexFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:AiNexPPORunnerCfg",
        },
    )

    # Stage 3 (pick-and-place) scaffolding, step 1 of 3 (2026-09-13): a SEPARATE task
    # variant, not a modification of the validated walking task above -- adds a graspable
    # object and an end-effector FrameTransformer to the scene, per the scoping in
    # HUMANOID_CURRICULUM.md (studied Isaac Lab's stock Franka-cube-lift task as the
    # reference pattern: object_ee_distance/object_is_lifted/object_goal_distance reward
    # design, isaaclab_tasks/manager_based/manipulation/lift/). Deliberately NOT adding any
    # reward yet -- confirming the object spawns/resets correctly and the FrameTransformer
    # reports sensible gripper positions first, per this project's incremental-smoke-test
    # discipline. A small local Cuboid primitive is used instead of an Isaac-Nucleus-hosted
    # asset (e.g. DexCube) to avoid any external asset/network dependency, matching this
    # project's local-asset-only convention throughout.
    #
    # IMPORTANT FIX found during smoke-testing: AiNex's normal walking task randomizes the
    # robot's spawn position AND full yaw rotation (+/-180 degrees) every reset
    # (self.events.reset_base). A stationary object placed at a fixed scene-local
    # coordinate would then rarely end up in front of the robot's actual (randomly rotated)
    # facing direction. Narrowed reset_base's pose range here (small x/y jitter, yaw fixed
    # near 0) so the robot reliably spawns facing a known direction, making a fixed object
    # placement in front of it meaningful for this first reach-task test.
    @configclass
    class AiNexPickPlaceRewards(AiNexRewards):
        # Disabled by default (weight=0.0), same pattern as bend_down_height -- only active
        # when a curriculum experiment explicitly overrides the weight. std=0.1 means the
        # reward reaches ~0.76 at 5cm distance, ~0.5 at 11cm -- reasonable for AiNex's small
        # scale (object is a 4cm cube).
        object_ee_distance = RewTerm(
            func=object_ee_distance,
            weight=0.0,
            params={"std": 0.1},
        )

        # ROOT CAUSE FOUND (2026-09-14): C057-C060's and C071/C072's identical collapse
        # (episode length pinned at 2.00, base_contact 1.0000) was NOT caused by the
        # support platform physically colliding with the robot -- confirmed false via
        # direct measurement (a standalone diagnostic instantiating the real env: the
        # robot's own links only extend to x=0.079m at rest, the platform's near face is
        # at x=0.26m, a full 0.18m of clearance) and via stepping the exact untrained
        # RSL-RL actor for hundreds of steps (episode lengths converge to a healthy ~45-55
        # steps, matching ordinary early-training behavior, not an instant fall). Reading
        # C072's full log (not just its tail) instead of only the final iteration showed
        # the real shape: episode length actually GROWS at first (23 -> 42 -> 57 -> 80 over
        # iterations 0-19), then collapses smoothly to ~2 by iteration ~70, with
        # value_function_loss falling steadily throughout the collapse (250 -> 0.3) -- a
        # textbook PPO convergence to a self-consistent bad local optimum ("fall
        # immediately, eat the one-time termination_penalty=-200, reset"), not a numerical
        # divergence or a physical/infra bug. This matches the pattern already seen (before
        # this session) in C058/C059. The plain Flat walking task never falls into this
        # trap in 79 successful runs because track_lin_vel_xy_exp/track_ang_vel_z_exp give
        # strong ongoing positive reward that dominates the accumulated per-step penalties
        # over a long episode -- PickPlace's added reach term doesn't change that reward
        # structure, so the difference must be that "keep going" isn't valued highly enough
        # per step relative to "die once, cheaply" once random policy variance nudges a
        # rollout toward early termination. Adding an explicit per-step alive bonus
        # (Isaac Lab's own stock mdp.is_alive, weight=0.15 -- matching official Unitree H1's
        # own config, researched from unitree_rl_gym earlier this session) directly
        # counteracts that incentive by making every additional step of survival its own
        # small reward, independent of whether the robot is walking well or reaching
        # accurately yet. Scoped to PickPlace only (not the base Flat task, which doesn't
        # need it) per this project's principle that new-skill reward changes must not
        # touch the already-validated walking gait.
        alive = RewTerm(func=mdp.is_alive, weight=0.15)

        # ROOT CAUSE FOUND (2026-09-15, round 2): direct log inspection (C093/C094, the
        # best-known round-1 result) showed joint_deviation_arms -- inherited unchanged
        # from AiNexRewards, designed to keep the arms STILL during pure walking -- costing
        # -0.17 to -0.19 per step, roughly 25-35x LARGER in magnitude than the entire
        # object_ee_distance reward (+0.005 to +0.007) it was supposedly competing against.
        # This penalty directly fights the one thing PickPlace needs the arm to do: move
        # away from its resting pose to reach/grasp. Disabling it for PickPlace specifically
        # (the base Flat walking task keeps it at -0.2, unchanged) -- there is no walking-
        # gait reason to penalize arm motion once reaching is the actual objective.
        joint_deviation_arms = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*sho_.*", ".*el_.*", ".*gripper"])},
        )

        # object_is_lifted and gripper_close_near_object (2026-09-15, round 2, refined round
        # 3): see their own function-level comments above for the full rationale -- added
        # after researching Isaac Lab's own stock lift/cabinet task reward structures and
        # finding round 1 only ever implemented the "reach" term, never anything that could
        # detect or encourage an actual grasp/lift. Round 3 fixed two concrete issues found
        # via direct measurement of round 2's own trained checkpoint (see
        # gripper_close_near_object's comment): the gate is now XY-only (Z was already fine)
        # at a measured, not guessed, threshold (0.10m, achieved ~16pct of the time per the
        # diagnostic), and the closedness formula no longer gives free credit for sitting at
        # the resting joint position. Both disabled by default (weight=0.0), matching this
        # project's additive/opt-in convention.
        object_is_lifted = RewTerm(
            func=object_is_lifted,
            weight=0.0,
            params={"minimal_height": 0.35, "object_cfg": SceneEntityCfg("object")},
        )
        gripper_close_near_object = RewTerm(
            func=gripper_close_near_object,
            weight=0.0,
            params={
                "xy_threshold": 0.10,
                "asset_cfg": SceneEntityCfg("robot", joint_names=["l_gripper"]),
                "object_cfg": SceneEntityCfg("object"),
                "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            },
        )

    @configclass
    class AiNexPickPlaceEnvCfg(AiNexFlatEnvCfg):
        rewards: AiNexPickPlaceRewards = AiNexPickPlaceRewards()

        def __post_init__(self):
            super().__post_init__()
            self.events.reset_base.params = {
                "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)},
                "velocity_range": {
                    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
                },
            }
            # Static support platform (2026-09-13): the object has gravity enabled and no
            # support otherwise simply falls to the ground floor within ~20 steps (confirmed
            # by direct measurement) -- not a bug, just an object with nothing under it.
            # A small fixed platform (matching Isaac Lab's own convention of a support table
            # in its stock lift task) keeps the object at a reachable height instead.
            #
            # REPOSITIONED AGAIN (2026-09-13, after C057-C060): the second placement (0.10,
            # 0.20, object center) with a TALL platform (size.z=0.26, spanning floor to
            # 0.26m -- nearly AiNex's full 0.28m standing height) caused the SAME collapse
            # regardless of reward weight (1.0/0.2/0.1), regardless of isolation vs normal
            # walking, and even with the reward weight set to near-zero (0.0001) -- this last
            # test was the key diagnostic: it proved the collapse was NOT the reward
            # incentive at all (ruled out via a direct trace confirming clean, non-NaN reward
            # values throughout), it was the mere PHYSICAL PRESENCE of the platform. A tall,
            # wide pillar only ~10-15cm from the robot's body, spanning nearly its full
            # height, sits squarely inside the normal arm/leg swing envelope during gait --
            # every stride likely collided with it. Fixed by moving the platform much further
            # forward (0.30m, well outside normal stride range for this small robot) and
            # making it much shorter (0.15m tall, well below torso height) so it no longer
            # intrudes on the swing envelope, while remaining reachable via a deliberate
            # forward lean/reach rather than being brushed by ordinary walking motion.
            # REPOSITIONED AGAIN (2026-09-14): the warm-start fix (see AiNexPickPlaceRewards'
            # "alive" comment) resolved the stability collapse, but 1500 iterations of
            # otherwise-successful training (C083/C084) left object_ee_distance reward
            # stuck at ~0.0 the entire time -- genuinely unlearned, not just slow. Root
            # cause: measured directly (a standalone diagnostic instantiating the real env)
            # that the left gripper's natural resting position is env-local
            # (~0.03-0.08, ~0.28-0.30, ~0.37), while this object sat at (0.30, 0.15, 0.17)
            # -- about 0.36m away. With this reward's tanh kernel (std=0.1), the useful
            # gradient basically vanishes past ~0.2m (1-tanh(2.0)=0.036, and falls further
            # from there), so the policy had no meaningful signal to ever discover reaching
            # was worth anything, regardless of training time. Moved much closer to the
            # gripper's actual resting reach (x=0.15, y=0.20) and lower (z=0.30, below the
            # resting arm's own z=0.367-0.387) to stay clear of the robot's own idle-pose
            # links while landing well inside the reward's effective range.
            self.scene.object_platform = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/ObjectPlatform",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.20, 0.14)),
                spawn=CuboidCfg(
                    size=(0.08, 0.08, 0.28),
                    collision_props=CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.35)),
                ),
            )
            self.scene.object = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.20, 0.30), rot=(1.0, 0.0, 0.0, 0.0)),
                spawn=CuboidCfg(
                    size=(0.04, 0.04, 0.04),
                    rigid_props=RigidBodyPropertiesCfg(disable_gravity=False),
                    mass_props=MassPropertiesCfg(mass=0.05),
                    collision_props=CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
                ),
            )
            self.scene.ee_frame = FrameTransformerCfg(
                prim_path="{ENV_REGEX_NS}/Robot/body_link",
                debug_vis=False,
                target_frames=[
                    FrameTransformerCfg.FrameCfg(
                        prim_path="{ENV_REGEX_NS}/Robot/l_gripper_link",
                        name="l_gripper",
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0)),
                    ),
                ],
            )

    globals()["AiNexPickPlaceEnvCfg"] = AiNexPickPlaceEnvCfg

    gym.register(
        id="Isaac-Velocity-Flat-AiNex-PickPlace-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:AiNexPickPlaceEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:AiNexPPORunnerCfg",
        },
    )
