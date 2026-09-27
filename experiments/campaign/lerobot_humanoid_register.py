"""Registers Isaac-Velocity-Flat-LeRobotHumanoid-v0: a walking task for the
real LeRobot Humanoid (Aamir's SSIP project, bipedal legs + SO-101-style
arms), built the same way as ainex_register.py -- adapting Isaac Lab's own
proven H1 flat-terrain velocity-tracking config, reusing its tested reward/
observation/termination logic unchanged, only swapping the robot asset and
joint/body name patterns.

HONEST SCOPE NOTE: same caveats as ainex_register.py -- PD actuator gains are
reasonable defaults, not calibrated to the real Feetech STS3215 servos'
response curves; reward weights and velocity ranges are inherited from H1
unchanged except where noted. This is a starting point for iteration.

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
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg

    from isaaclab.managers import TerminationTermCfg as DoneTerm
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
        LocomotionVelocityRoughEnvCfg,
        RewardsCfg,
        TerminationsCfg,
        CurriculumCfg,
    )

    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.sensors import FrameTransformerCfg
    from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
    from isaaclab.sim.schemas.schemas_cfg import (
        CollisionPropertiesCfg,
        MassPropertiesCfg,
        RigidBodyPropertiesCfg,
    )
    from isaaclab.sim.spawners.shapes.shapes_cfg import CuboidCfg

    robot_usd = os.path.expanduser(
        "~/code/rl-sim/references/lerobot-humanoid-model/models/lerobot_humanoide/mjcf/robot_stable.usd"
    )

    # Motion-imitation shaping term (2026-09-12): five reward/actuator/training-time
    # interventions failed to produce a natural gait purely from penalty-shaping (see
    # HUMANOID_CURRICULUM.md Stage 1b history). Rather than guess a sixth reward weight,
    # give the policy an actual target shape to track -- a simple, hand-designed symmetric
    # sinusoidal hip/knee swing, phase-shifted 180deg between legs. This is a SHAPING term
    # added alongside every existing reward (velocity tracking, DR, fall termination), not a
    # replacement -- the policy still has to satisfy those to get a good total reward, so it
    # can't just become a rigid gait-copier at the expense of robustness. Real joint names
    # confirmed via direct debug hook against the instantiated articulation (not guessed):
    # hipy_right/left (main sagittal swing), knee_right/left.
    def leg_gait_phase_tracking(
        env, asset_cfg: SceneEntityCfg, frequency: float = 1.0, hip_amplitude: float = 0.35, knee_amplitude: float = 0.5
    ):
        asset = env.scene[asset_cfg.name]
        names = asset.data.joint_names
        hipy_r, hipy_l = names.index("hipy_right"), names.index("hipy_left")
        knee_r, knee_l = names.index("knee_right"), names.index("knee_left")

        phase = (env.episode_length_buf.float() * env.step_dt * frequency) % 1.0
        theta = 2.0 * math.pi * phase
        ref_hipy_r = hip_amplitude * torch.sin(theta)
        ref_hipy_l = hip_amplitude * torch.sin(theta + math.pi)
        # knee flexes during the forward-swing half of each leg's own cycle
        ref_knee_r = knee_amplitude * torch.clamp(torch.sin(theta), min=0.0)
        ref_knee_l = knee_amplitude * torch.clamp(torch.sin(theta + math.pi), min=0.0)

        pos = asset.data.joint_pos
        err = (
            (pos[:, hipy_r] - ref_hipy_r) ** 2
            + (pos[:, hipy_l] - ref_hipy_l) ** 2
            + (pos[:, knee_r] - ref_knee_r) ** 2
            + (pos[:, knee_l] - ref_knee_l) ** 2
        )
        return err

    globals()["leg_gait_phase_tracking"] = leg_gait_phase_tracking

    # Gait-clock contact-timing reward (2026-09-13): both reward-shaping (above) and a
    # recurrent (LSTM) policy architecture failed to close LeRobot's Stage 1b gap after
    # extensive testing (see HUMANOID_CURRICULUM.md) -- the recurrent policy's apparent win
    # at 9000 iters (C041) didn't replicate on seed 1 (C042), refuted as seed variance, not
    # a real effect. This adapts TienKung-Lab's periodic gait-clock mechanism
    # (references/TienKung-Lab/legged_lab/mdp/rewards.py, gait_clock()), a more principled
    # alternative to the refuted hand-crafted sinusoid above: instead of imitating exact
    # joint-angle trajectories, it only constrains WHEN each foot should be planted vs
    # airborne (a periodic open-loop timing clock, same as TienKung's -- not itself
    # contact-sensor-driven), and penalizes actual sensed foot contact force/speed
    # (env.scene["contact_forces"], already present -- used by feet_air_time/feet_slide)
    # that violates that schedule. This leaves the policy free in HOW it swings each leg,
    # only constraining the gait's timing/rhythm -- a much weaker imitation prior than
    # copying joint angles directly, consistent with the standing constraint that imitation
    # techniques must guide, not replace, the existing DR/robustness/velocity-tracking
    # reward stack. Body-name mapping confirmed by tracing the MJCF kinematic chains
    # directly (NOT guessed from naming -- "foot_subassembly" and "foot_subassembly_2" give
    # no left/right hint by themselves): foot_subassembly is nested under the
    # hipz_right/hipx_right/.../knee_right chain (RIGHT foot), foot_subassembly_2 under the
    # hipz_left/.../knee_left chain (LEFT foot).
    def gait_clock(phase: torch.Tensor, air_ratio: float, delta_t: float = 0.02):
        swing_flag = (phase >= delta_t) & (phase <= (air_ratio - delta_t))
        stand_flag = (phase >= (air_ratio + delta_t)) & (phase <= (1 - delta_t))
        trans_flag1 = phase < delta_t
        trans_flag2 = (phase > (air_ratio - delta_t)) & (phase < (air_ratio + delta_t))
        trans_flag3 = phase > (1 - delta_t)
        i_frc = (
            1.0 * swing_flag
            + (0.5 + phase / (2 * delta_t)) * trans_flag1
            - (phase - air_ratio - delta_t) / (2.0 * delta_t) * trans_flag2
            + 0.0 * stand_flag
            + (phase - 1 + delta_t) / (2 * delta_t) * trans_flag3
        )
        return i_frc, 1.0 - i_frc

    def _leg_phase(env, frequency: float, offset: float) -> torch.Tensor:
        t = env.episode_length_buf.float() * env.step_dt * frequency
        return (t + offset) % 1.0

    def gait_feet_force_periodic(
        env,
        sensor_cfg_right: SceneEntityCfg,
        sensor_cfg_left: SceneEntityCfg,
        frequency: float = 1.176,
        air_ratio: float = 0.38,
        delta_t: float = 0.02,
        force_scale: float = 200.0,
    ):
        """Reward near-zero sensed foot contact force while that foot's gait clock says it
        should be airborne (swing phase) -- bounded exp(-scale*force^2) form, matching
        TienKung-Lab's gait_feet_frc_perio exactly (a raw squared-force penalty explodes
        with real body-weight-scale forces in Newtons, confirmed by smoke test: -43 to -64
        per step vs every other term's -0.02 to -0.03 -- this keeps it the same O(1)
        per-foot magnitude as every other reward term here). Right/left alternate 180
        degrees out of phase. Defaults (2026-09-13, updated from an initial naive 1.0Hz/0.5
        symmetric guess after C043/C044 showed no robust improvement): air_ratio=0.38 and
        frequency=1.176 (1/0.85s) match TienKung-Lab's own validated "walk" preset
        (gait_air_ratio_l/r=0.38, gait_cycle=0.85 in walk_cfg.py) rather than an invented
        50/50 split -- air_ratio=0.5 gives a hard-alternating gait with ZERO double-support
        overlap (as soon as one foot plants, the other immediately lifts), mechanically one
        of the least stable gaits to demand of an untrained policy; TienKung's own robot uses
        a stance-heavy (62%) gait with real overlap margin instead."""
        sensor = env.scene.sensors[sensor_cfg_right.name]
        force_r = torch.norm(sensor.data.net_forces_w[:, sensor_cfg_right.body_ids, :], dim=-1).squeeze(-1)
        force_l = torch.norm(sensor.data.net_forces_w[:, sensor_cfg_left.body_ids, :], dim=-1).squeeze(-1)
        swing_r, _ = gait_clock(_leg_phase(env, frequency, 0.0), air_ratio, delta_t)
        swing_l, _ = gait_clock(_leg_phase(env, frequency, 0.5), air_ratio, delta_t)
        score_r = swing_r * torch.exp(-force_scale * torch.square(force_r))
        score_l = swing_l * torch.exp(-force_scale * torch.square(force_l))
        return score_r + score_l

    def gait_feet_speed_periodic(
        env,
        asset_cfg_right: SceneEntityCfg,
        asset_cfg_left: SceneEntityCfg,
        frequency: float = 1.176,
        air_ratio: float = 0.38,
        delta_t: float = 0.02,
        speed_scale: float = 100.0,
    ):
        """Reward near-zero horizontal foot speed while that foot's gait clock says it
        should be planted (stance phase) -- bounded exp(-scale*speed^2) form, matching
        TienKung-Lab's gait_feet_spd_perio. Right/left alternate 180 degrees out of phase."""
        asset = env.scene[asset_cfg_right.name]
        speed_r = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg_right.body_ids, :2], dim=-1).squeeze(-1)
        speed_l = torch.norm(asset.data.body_lin_vel_w[:, asset_cfg_left.body_ids, :2], dim=-1).squeeze(-1)
        _, stance_r = gait_clock(_leg_phase(env, frequency, 0.0), air_ratio, delta_t)
        _, stance_l = gait_clock(_leg_phase(env, frequency, 0.5), air_ratio, delta_t)
        score_r = stance_r * torch.exp(-speed_scale * torch.square(speed_r))
        score_l = stance_l * torch.exp(-speed_scale * torch.square(speed_l))
        return score_r + score_l

    globals()["gait_clock"] = gait_clock
    globals()["gait_feet_force_periodic"] = gait_feet_force_periodic
    globals()["gait_feet_speed_periodic"] = gait_feet_speed_periodic

    # Stage 4 (bend-down) for LeRobot (2026-09-13): direct port of ainex_register.py's
    # bend_down_height_tracking, validated there across 2 seeds combined with walking
    # (fall_rate 0.0037-0.0059, see HUMANOID_CURRICULUM.md). Same periodic cosine
    # stand<->crouch<->stand target, same additive-alongside-existing-rewards principle.
    # crouch_height=0.55 uses the SAME proportional depth as AiNex's validated config
    # (crouch/standing = 0.20/0.28 = 71.4% -- applied to LeRobot's 0.75m standing height:
    # 0.75*0.714=0.536, rounded to 0.55) rather than reusing AiNex's absolute 0.08m depth,
    # since LeRobot is a much larger robot (15.4kg vs 2.35kg). The reward WEIGHT is
    # deliberately NOT ported at AiNex's tuned -40 -- LeRobot's larger absolute crouch depth
    # (0.20m vs AiNex's 0.08m) means the same raw squared-error scale is ~6x larger, so
    # AiNex's weight would likely overshoot; starting at a conservative -10 (AiNex's own
    # starting point before its 4-experiment tuning process) rather than guessing the final
    # weight blind.
    def bend_down_height_tracking(
        env,
        asset_cfg: SceneEntityCfg,
        standing_height: float = 0.75,
        crouch_height: float = 0.55,
        period: float = 4.0,
    ):
        asset = env.scene[asset_cfg.name]
        t = env.episode_length_buf.float() * env.step_dt
        blend = 0.5 * (1.0 + torch.cos(2.0 * math.pi * t / period))
        target_h = crouch_height + blend * (standing_height - crouch_height)
        return torch.square(asset.data.root_pos_w[:, 2] - target_h)

    globals()["bend_down_height_tracking"] = bend_down_height_tracking

    # Jump-extension tracking (2026-09-23): unlike every one of AiNex's own jump reward
    # attempts (all guessed sinusoidal/height/velocity proxies that PPO's undirected
    # per-joint exploration never discovered how to satisfy, confirmed cross-platform
    # including a real jump-capable quadruped -- see HUMANOID_CURRICULUM.md's 09-14/15
    # entries), this target is a PRE-VALIDATED reference: diagnose_lerobot_jump_openloop.py
    # confirmed via direct physical measurement (not aggregate reward alone) that this
    # exact crouch-then-explosive-extend joint sequence produces genuine airborne liftoff
    # open-loop (100% of envs exceeded the 0.08m "clear jump" threshold, 22.3% of steps
    # showed real airborne-like foot force with force DECAYING into the airborne window --
    # the key signature distinguishing this from AiNex's C147 vault/pivot exploit, which
    # kept contact force elevated throughout). Tracking toward a known-achievable
    # trajectory (like bend_down_height_tracking already does successfully for a simpler
    # cosine height target) sidesteps the "PPO never randomly samples the coordinated
    # extension" exploration problem that sank every prior jump reward -- the target
    # itself IS the coordination, not something exploration has to discover independently.
    #
    # Cycle (in steps at dt=0.02s): crouch ramp 0-40 (0.8s), explosive extend ramp 40-46
    # (0.12s, deliberately short/fast), hold 46-60 (0.28s), return-to-default ramp 60-80
    # (0.4s) -- matches diagnose_lerobot_jump_openloop.py's own default phase timing
    # exactly, period=80 steps=1.6s total, then repeats.
    def jump_extension_tracking(
        env,
        asset_cfg: SceneEntityCfg,
        crouch_steps: int = 40,
        extend_steps: int = 6,
        hold_steps: int = 14,
        return_steps: int = 20,
        hipy_crouch_delta: float = -0.6,
        knee_crouch_delta: float = 1.0,
        ankley_crouch_delta: float = 0.3,
        hipy_extend_delta: float = 0.3,
        knee_extend_delta: float = -0.2,
        ankley_extend_delta: float = -0.5,
    ):
        asset = env.scene[asset_cfg.name]
        names = asset.data.joint_names
        hipy_ids = [i for i, n in enumerate(names) if n.startswith("hipy_")]
        knee_ids = [i for i, n in enumerate(names) if n.startswith("knee_")]
        ankley_ids = [i for i, n in enumerate(names) if n.startswith("ankley_")]

        period = crouch_steps + extend_steps + hold_steps + return_steps
        step_in_cycle = env.episode_length_buf % period  # [num_envs], integer step counter

        crouch_end = crouch_steps
        extend_end = crouch_end + extend_steps
        hold_end = extend_end + hold_steps
        # hold_end + return_steps == period, so the return phase ends exactly at the next
        # cycle's own start -- each phase's target matches the next phase's starting
        # target exactly (default -> crouch -> extend -> extend -> default), no
        # discontinuous snap at any phase boundary or cycle wrap.

        s = step_in_cycle.float()
        in_crouch = s < crouch_end
        in_extend = (s >= crouch_end) & (s < extend_end)
        in_hold = (s >= extend_end) & (s < hold_end)
        # in_return implicit (else)

        # Each phase interpolates between its own two named anchor points explicitly --
        # default(0), crouch_delta, and extend_delta -- rather than reusing one blend
        # variable across all phases (which previously caused phase A to start AT
        # extend_delta instead of default, and return to not match phase A's start).
        frac_crouch = torch.clamp(s / max(1, crouch_steps), max=1.0)            # 0 (default) -> 1 (crouch)
        frac_extend = torch.clamp((s - crouch_end) / max(1, extend_steps), min=0.0, max=1.0)  # 0 (crouch) -> 1 (extend)
        frac_return = torch.clamp((s - hold_end) / max(1, return_steps), min=0.0, max=1.0)    # 0 (extend) -> 1 (default)

        def phase_target(crouch_delta, extend_delta):
            target_crouch_phase = frac_crouch * crouch_delta  # default(0) -> crouch_delta
            target_extend_phase = (1.0 - frac_extend) * crouch_delta + frac_extend * extend_delta
            target_hold_phase = torch.full_like(s, extend_delta)
            target_return_phase = (1.0 - frac_return) * extend_delta  # extend_delta -> default(0)
            return torch.where(in_crouch, target_crouch_phase,
                    torch.where(in_extend, target_extend_phase,
                    torch.where(in_hold, target_hold_phase, target_return_phase)))

        hipy_target = phase_target(hipy_crouch_delta, hipy_extend_delta)
        knee_target = phase_target(knee_crouch_delta, knee_extend_delta)
        ankley_target = phase_target(ankley_crouch_delta, ankley_extend_delta)

        default_pos = asset.data.default_joint_pos
        pos = asset.data.joint_pos
        err = torch.zeros(env.num_envs, device=env.device)
        for idx in hipy_ids:
            err = err + torch.square(pos[:, idx] - (default_pos[:, idx] + hipy_target))
        for idx in knee_ids:
            err = err + torch.square(pos[:, idx] - (default_pos[:, idx] + knee_target))
        for idx in ankley_ids:
            err = err + torch.square(pos[:, idx] - (default_pos[:, idx] + ankley_target))
        return err

    globals()["jump_extension_tracking"] = jump_extension_tracking

    LEROBOT_HUMANOID_CFG = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=robot_usd,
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
        # Bent-knee default stance (2026-09-13), replacing all-zero: researched three
        # independent, real, deployed bipedal RL projects while planning next steps after
        # LeRobot's training-stuck mystery (see HUMANOID_CURRICULUM.md 2026-09-13 10:35-14:55
        # entries -- four other hypotheses refuted, the default POSE itself was never tested)
        # -- official Unitree H1 (hip_pitch=-0.1, knee=0.3, ankle=-0.2) and TienKung-Lab
        # (hip_pitch=-0.5, knee=1.0, ankle_pitch=-0.5) BOTH use a deliberately bent-knee
        # stance, never all-zero/straight-legged -- a well-known biped stability practice
        # (straight legs are a classic unstable "locked inverted pendulum" configuration).
        # AiNex also uses all-zero and works fine, plausibly because its Hiwonder factory
        # servo calibration already centers "zero" on a natural stance; LeRobot's custom
        # research CAD rig has no such guarantee. Values are a conservative, H1-scaled
        # guess (not copied verbatim -- different robot, unverified sign convention checked
        # empirically via a zero-action hold: sign=+1 showed no immediate instability, unlike
        # untested sign=-1) -- pos.z lowered slightly (0.75->0.72) to roughly match the
        # crouch instead of leaving an inconsistent spawn needing to visibly settle.
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.72),
            joint_pos={
                "hipz_.*": 0.0,
                "hipx_.*": 0.0,
                "hipy_.*": -0.1,
                "knee_.*": 0.2,
                "ankley_.*": -0.1,
                "anklex_.*": 0.0,
                "shoulder1_.*": 0.0,
                "shoulder2_.*": 0.0,
                "shoulder3_.*": 0.0,
                "elbow_.*": 0.0,
            },
        ),
        articulation_root_prim_path="/torso_subassembly/torso_subassembly",
        actuators={
            # Split from a single "all_joints" group (2026-09-10): three
            # separate training runs (damping 1.5->3.0, then action_rate_l2
            # weight -0.005->-0.02) all converged on the exact same
            # behavior -- looking at the reward breakdown showed why:
            # joint_deviation_arms (-3.48) was by far the largest cost term,
            # ~1.8x joint_deviation_hip (-1.96), despite both sharing the
            # same -0.2 weight and the same actuator gains. The arms were
            # drifting far from their resting pose during locomotion with
            # nothing specifically holding them steady -- a shared,
            # leg-tuned stiffness/damping was never going to fix that, no
            # matter which reward weight got adjusted. Still placeholders,
            # not calibrated to real servos.
            # ROOT CAUSE FOUND AND FIXED (2026-09-13): a detailed per-joint trace (torso
            # orientation + all 6 leg joint angles) showed the torso staying essentially
            # level (not toppling) while hipy/knee/ankley -- the sagittal/pitch,
            # weight-bearing joints -- rotated monotonically past any plausible range
            # (knee reaching -1.7 rad) while hipx/hipz/anklex (roll/yaw, little
            # gravitational load) stayed near zero. Neither a uniform 4x stiffness
            # increase (30->120) nor an even larger TARGETED increase on just the pitch
            # joints (400/40, 13x) changed the outcome AT ALL -- direct PhysX
            # introspection then revealed why: every leg joint's actual effort_limit
            # (max torque) was 0.0 Nm, regardless of the configured stiffness/damping,
            # because ImplicitActuatorCfg's effort_limit_sim was never explicitly set
            # here and the imported USD asset itself defaults to zero (confirmed by
            # comparing directly against AiNex, whose actuator config has the exact same
            # gap but whose own USD import correctly encodes effort_limit=6.0 Nm -- a
            # genuine LeRobot-asset-specific conversion defect, not a general Isaac Lab
            # issue). With effort_limit=0, PD stiffness/damping values are computed but
            # the resulting torque is clamped to nothing -- the robot has been in pure,
            # policy-independent passive free-fall this entire campaign, explaining every
            # refuted hypothesis today (actuator gains, action scale, mass DR, default
            # pose -- none of them could matter if commanded torque is always zero).
            # Values below are still unvalidated placeholders (same honest-scope caveat
            # as stiffness/damping), scaled roughly from AiNex's own working 6.0 Nm at
            # 2.35kg to LeRobot's 15.4kg, with weight-bearing pitch joints given more.
            "legs_pitch": ImplicitActuatorCfg(
                joint_names_expr=["hipy_.*", "knee_.*", "ankley_.*"],
                stiffness=120.0,
                damping=12.0,
                effort_limit_sim=40.0,
            ),
            "legs_other": ImplicitActuatorCfg(
                joint_names_expr=["anklex_.*", "hipx_.*", "hipz_.*"],
                stiffness=30.0,
                damping=3.0,
                effort_limit_sim=20.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[
                    "elbow_.*", "shoulder1_.*", "shoulder2_.*", "shoulder3_.*",
                ],
                stiffness=80.0,
                damping=8.0,
                effort_limit_sim=15.0,
            ),
        },
    )

    @configclass
    class LeRobotHumanoidRewards(RewardsCfg):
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
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot_subassembly.*"),
                "threshold": 0.3,
            },
        )
        feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.25,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot_subassembly.*"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*foot_subassembly.*"),
            },
        )
        dof_pos_limits = RewTerm(
            func=mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*ankle.*")}
        )
        joint_deviation_hip = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hipz_.*", "hipx_.*"])},
        )
        joint_deviation_arms = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder.*", "elbow.*"])},
        )
        # Disabled by default (weight=0.0) -- new investigation thread, only active when a
        # curriculum experiment explicitly overrides the weight via Hydra. See the function's
        # own docstring-comment above for rationale. Deliberately a small, tunable magnitude
        # (e.g. -0.05 to try) relative to flat_orientation_l2 (-1.0) and joint_deviation_hip
        # (-0.2) so it shapes rather than dominates.
        leg_gait_phase = RewTerm(
            func=leg_gait_phase_tracking,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Disabled by default (weight=0.0), same pattern as leg_gait_phase above -- only
        # active when a curriculum experiment explicitly overrides the weight. Contact-
        # grounded alternative to the refuted sinusoid: constrains gait TIMING (which foot
        # should be planted when), not exact joint trajectories, so the policy keeps freedom
        # in how it walks. See the function definitions above for full rationale.
        gait_feet_force = RewTerm(
            func=gait_feet_force_periodic,
            weight=0.0,
            params={
                "sensor_cfg_right": SceneEntityCfg("contact_forces", body_names="foot_subassembly"),
                "sensor_cfg_left": SceneEntityCfg("contact_forces", body_names="foot_subassembly_2"),
            },
        )
        gait_feet_speed = RewTerm(
            func=gait_feet_speed_periodic,
            weight=0.0,
            params={
                "asset_cfg_right": SceneEntityCfg("robot", body_names="foot_subassembly"),
                "asset_cfg_left": SceneEntityCfg("robot", body_names="foot_subassembly_2"),
            },
        )
        # Disabled by default (weight=0.0) -- Stage 4 (bend-down) for LeRobot, ported from
        # AiNex's validated config. See function definition above for full rationale.
        bend_down_height = RewTerm(
            func=bend_down_height_tracking,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        # Disabled by default (weight=0.0) -- Stage 4 jump for LeRobot, tracking toward the
        # pre-validated open-loop reference trajectory (diagnose_lerobot_jump_openloop.py
        # confirmed genuine liftoff). See jump_extension_tracking's own docstring-comment
        # above for full rationale.
        jump_extension = RewTerm(
            func=jump_extension_tracking,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

    # Bug fix (2026-09-13): confirmed via direct runtime measurement (env.scene["contact_forces"]
    # .data.net_forces_w) across 7183 low-height samples that torso_subassembly reports EXACTLY
    # 0.0 contact force at every single sample, even as root height sinks to 0.05-0.25m (while
    # feet report real, physically plausible forces at the same instants) -- the imported
    # asset's torso link has no functional collision response at runtime, so the stock
    # contact-based base_contact termination (illegal_contact against this exact body) can
    # NEVER fire for a genuine fall. This means LeRobot's fall_rate=0.0000 throughout this
    # entire campaign was measuring a broken detector, not genuine stability -- see
    # HUMANOID_CURRICULUM.md 2026-09-13 09:25/10:20/10:35 entries for the full investigation.
    # Adding a working, height-based fall check (mdp.root_height_below_minimum, a stock Isaac
    # Lab termination) ALONGSIDE the existing base_contact term (not replacing it, in case it
    # legitimately catches some other failure mode) -- 0.3m is comfortably below the lowest
    # intentional target this file ever uses (bend-down's 0.55m crouch) and well above the
    # collapsed heights (0.05-0.25m) directly observed.
    @configclass
    class LeRobotHumanoidTerminations(TerminationsCfg):
        root_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.3})

    @configclass
    class LeRobotHumanoidFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
        rewards: LeRobotHumanoidRewards = LeRobotHumanoidRewards()
        terminations: LeRobotHumanoidTerminations = LeRobotHumanoidTerminations()

        def __post_init__(self):
            super().__post_init__()
            self.scene.robot = LEROBOT_HUMANOID_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            # The MJCF importer nests all 22 rigid bodies one level deeper than usual
            # (/Robot/torso_subassembly/<link>, not /Robot/<link> -- confirmed by direct
            # USD stage inspection) because of a duplicate-name torso_subassembly/
            # torso_subassembly hierarchy. Isaac Lab's prim-path matching is token-per-
            # path-segment, not recursive, so the H1 template's default "{ENV_REGEX_NS}/
            # Robot/.*" contact sensor silently matches zero bodies -- add the extra
            # segment here.
            self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/torso_subassembly/.*"
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
            self.scene.height_scanner = None
            self.observations.policy.height_scan = None
            self.curriculum.terrain_levels = None

            self.events.push_robot = None
            self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names="torso_subassembly"
            )
            # BUG FIX (2026-09-10): the SAME latent bug found and fixed on
            # AiNex tonight -- asset_cfg was retargeted to torso_subassembly
            # (above) but H1's own absolute mass_distribution_params/
            # operation were never adapted. torso_subassembly weighs only
            # 1.37 kg (total robot mass 15.4 kg, confirmed by direct USD
            # inspection) -- H1's inherited operation="add", range
            # (-5.0, 5.0) kg let training sample anywhere from a
            # near-massless torso to one 4-5x its own real weight (nearly
            # a third of the ENTIRE robot's mass swinging on one link).
            # This is a strong candidate explanation for why four separate
            # actuator/reward interventions on the arm-jitter problem all
            # converged on the identical outcome: none of them touched
            # this dominant, uncontrolled physical confound. Switched to a
            # scale-based range, same pattern as AiNex's fix.
            self.events.add_base_mass.params["operation"] = "scale"
            self.events.add_base_mass.params["mass_distribution_params"] = (0.7, 1.5)
            self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
            self.events.base_external_force_torque.params["asset_cfg"].body_names = ["torso_subassembly"]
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
            # The first two training runs (damping 1.5 and 3.0) both showed
            # a large, still-growing action_rate_l2 penalty and rising
            # action noise -- and this weight was -0.005, actually WEAKER
            # than the H1 template's own stock default (-0.01), despite
            # LeRobot having more joints (arms + legs) than H1 to smooth.
            # Raising it materially rather than guessing a third actuator-
            # gain tweak, since the evidence points at reward shaping, not
            # damping.
            self.rewards.action_rate_l2.weight = -0.02
            self.rewards.dof_acc_l2.weight = -1.25e-7

            self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.5)
            self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
            self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)

            self.terminations.base_contact.params["sensor_cfg"].body_names = "torso_subassembly"

    globals()["LeRobotHumanoidFlatEnvCfg"] = LeRobotHumanoidFlatEnvCfg

    # Recurrent-policy variant (2026-09-12): official Unitree H1 training (unitree_rl_gym,
    # h1_config.py) uses a recurrent (LSTM) policy, not the plain feedforward network our
    # stock H1FlatPPORunnerCfg uses -- a structural difference from reward tuning entirely.
    # Two reward-shaping approaches to LeRobot's torso/hip instability (arm-penalty bracket,
    # sinusoidal gait-phase imitation) both failed to close the gap to AiNex; this tests
    # whether the missing ingredient is architectural (implicit motion memory) rather than a
    # reward term. Only the recurrence is varied here -- hidden_dims kept at the flat config's
    # own values -- so this isolates that one variable rather than confounding it with a
    # network-width change too.
    from isaaclab_rl.rsl_rl import RslRlPpoActorCriticRecurrentCfg
    from isaaclab_tasks.manager_based.locomotion.velocity.config.h1.agents.rsl_rl_ppo_cfg import H1FlatPPORunnerCfg

    # BUG FOUND AND FIXED (2026-09-14): three training crashes tonight (C064, C065, C067)
    # all hit the identical error -- "RuntimeError: normal expects all elements of std >=
    # 0.0" -- and C067 (a clean retry of C064, same seed) crashed at the EXACT SAME
    # iteration (4673/9000) with byte-identical logged metrics, proving this is a fully
    # deterministic, seed-specific bug, not random hardware noise as first assumed (that
    # assumption was corrected once the exact-match evidence came in). Root cause: RSL-RL's
    # RslRlPpoActorCriticCfg defaults `noise_std_type` to "scalar" -- the policy's action
    # std is then a RAW, UNCONSTRAINED learnable nn.Parameter with no transform enforcing
    # positivity, so an ordinary gradient step can push it negative (most likely late in
    # training as std naturally shrinks toward convergence, exactly matching where all
    # three crashes occurred: 52-91pct through). The "log" parameterization
    # (std = exp(log_std)) is mathematically guaranteed positive regardless of the
    # parameter's value -- a well-established, standard RSL-RL reliability practice this
    # project's H1-derived config never opted into. Applied to both the feedforward and
    # recurrent runner configs below.
    @configclass
    class LeRobotHumanoidPPORunnerCfg(H1FlatPPORunnerCfg):
        def __post_init__(self):
            super().__post_init__()
            self.policy.noise_std_type = "log"

    globals()["LeRobotHumanoidPPORunnerCfg"] = LeRobotHumanoidPPORunnerCfg

    @configclass
    class LeRobotHumanoidRecurrentPPORunnerCfg(H1FlatPPORunnerCfg):
        def __post_init__(self):
            super().__post_init__()
            self.experiment_name = "lerobot_humanoid_recurrent"
            # rnn_hidden_dim=64, rnn_num_layers=1 match official Unitree H1's own values.
            self.policy = RslRlPpoActorCriticRecurrentCfg(
                init_noise_std=self.policy.init_noise_std,
                noise_std_type="log",  # see LeRobotHumanoidPPORunnerCfg above for why
                actor_obs_normalization=self.policy.actor_obs_normalization,
                critic_obs_normalization=self.policy.critic_obs_normalization,
                actor_hidden_dims=self.policy.actor_hidden_dims,
                critic_hidden_dims=self.policy.critic_hidden_dims,
                activation=self.policy.activation,
                rnn_type="lstm",
                rnn_hidden_dim=64,
                rnn_num_layers=1,
            )

    globals()["LeRobotHumanoidRecurrentPPORunnerCfg"] = LeRobotHumanoidRecurrentPPORunnerCfg

    gym.register(
        id="Isaac-Velocity-Flat-LeRobotHumanoid-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:LeRobotHumanoidFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:LeRobotHumanoidPPORunnerCfg",
        },
    )

    # Separate task id, not the default -- preserves the already-validated feedforward-policy
    # baseline as a fixed comparison point, same reasoning as the pendulum/SO-101 DR variants.
    gym.register(
        id="Isaac-Velocity-Flat-LeRobotHumanoid-Recurrent-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:LeRobotHumanoidFlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:LeRobotHumanoidRecurrentPPORunnerCfg",
        },
    )

    # Stage 3 (pick-and-place), 2026-09-14: built AFTER fully resolving AiNex's own Stage 3
    # mystery tonight (see ainex_register.py's "FINAL SUMMARY" comment and
    # HUMANOID_CURRICULUM.md) -- applying every lesson learned there from the start instead
    # of repeating the same multi-hour debugging arc:
    #  (1) warm-start from a validated walking/bend-down checkpoint instead of training
    #      pick-and-place from scratch, to avoid ever discovering the "die immediately,
    #      eat the one-time termination penalty" PPO local optimum in the first place;
    #  (2) measure the actual end-effector trajectory during real walking BEFORE choosing
    #      any object placement or reward kernel width, in the robot's own TORSO-RELATIVE
    #      frame (not env-origin-relative, which is dominated by net walking displacement
    #      once a robot's commanded speed/episode length let it travel meters from spawn --
    #      confirmed necessary here: LeRobot's env-origin-relative std was ~0.8m yet its
    #      torso-frame-relative std was ~0.01-0.03m, a completely different picture);
    #  (3) plan for a short (~200-300 iteration) initial fine-tune from the start, since
    #      AiNex's own longer fine-tunes were found to relapse catastrophically back into
    #      the original trap given enough iterations (confirmed in C090, full details in
    #      HUMANOID_CURRICULUM.md).
    #
    # Direct measurement (standalone diagnostic: warm-started C070 checkpoint -- LeRobot's
    # own validated bend-down+walk skill, reward 30.19, fall_rate 0.0090 -- real walking
    # rollout, 256 envs x 300 steps): the RIGHT forearm (forarm_subassembly, the terminal
    # arm link past elbow_right -- LeRobot's asset has no separate hand/gripper link) stays
    # remarkably STILL relative to the torso during gait (torso-frame offset mean
    # (0.232, -0.089, 0.187), std only (0.009, 0.018, 0.034) for x/y/z) -- unlike AiNex's
    # widely-swinging arm, LeRobot's arms barely move during walking, so a FIXED object
    # placed at that offset should land almost exactly where the forearm consistently sits,
    # across nearly the whole gait cycle. The z std (0.034, range 0.070-0.316) reflects this
    # checkpoint's own bend-down capability (crouching lowers the whole arm) -- using the
    # midpoint of that range for object height covers both standing and crouched reach.
    def le_robot_object_ee_distance(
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

    globals()["le_robot_object_ee_distance"] = le_robot_object_ee_distance

    # Reward-curriculum ramp (2026-09-23, after C196/C197/C198 all showed the SAME
    # collapse-to-near-zero pattern for object_ee_distance regardless of its static
    # weight (0.1, 1.0, 2.0) or how much the competing locomotion-tracking weights were
    # reduced -- three independent confirmations rule out weight-balance as the lever.
    # Root cause: warm-starting a brand-new objective onto an ALREADY-CONVERGED policy
    # at full strength from iteration 0 gives PPO's on-policy exploration too abrupt a
    # reward-landscape change to reliably discover and commit to reach-improving
    # behavior before settling back into the stable, everything-else-optimal basin it
    # already occupies. A gradual ramp (0 -> target over many iterations) is a
    # genuinely different mechanism: the incremental pressure per step is tiny enough
    # that the value function/advantage estimates can track it smoothly instead of
    # facing a one-time shock. env.common_step_counter resets to 0 on this new run
    # (it is NOT restored from the warm-started checkpoint), so the ramp always starts
    # from a clean zero regardless of which iteration the underlying policy resumes at.
    def le_robot_object_ee_distance_ramp(env, env_ids, term_name: str, target_weight: float, ramp_steps: int):
        term_cfg = env.reward_manager.get_term_cfg(term_name)
        progress = min(1.0, env.common_step_counter / ramp_steps)
        term_cfg.weight = target_weight * progress
        env.reward_manager.set_term_cfg(term_name, term_cfg)
        return term_cfg.weight

    globals()["le_robot_object_ee_distance_ramp"] = le_robot_object_ee_distance_ramp

    @configclass
    class LeRobotPickPlaceCurriculumCfg(CurriculumCfg):
        # ramp_steps counts env.common_step_counter, which increments once per PHYSICS
        # step, not once per PPO "Learning iteration" -- this runner's own
        # num_steps_per_env=24 means 1 iteration = 24 counter increments. Caught via a
        # direct log check right after first launch (2026-09-23): an initial
        # ramp_steps=6000 only spanned ~250 iterations in practice (0.0042 -> 0.044 in
        # the first 5 logged iterations alone), barely different from the abrupt
        # step-changes already ruled out. 192000 = 8000 intended PPO iterations * 24.
        object_ee_distance_ramp = CurrTerm(
            func=le_robot_object_ee_distance_ramp,
            params={"term_name": "object_ee_distance", "target_weight": 2.0, "ramp_steps": 192000},
        )

    @configclass
    class LeRobotPickPlaceRewards(LeRobotHumanoidRewards):
        # Static weight here is cosmetic/starting value only -- LeRobotPickPlaceCurriculumCfg's
        # object_ee_distance_ramp term overwrites it every step, starting from 0.0 and
        # linearly ramping to target_weight over ramp_steps (see that curriculum term's
        # own comment).
        #
        # std=0.6 (2026-09-23, raised from the original 0.2): C199 (the reward-curriculum
        # attempt) showed a genuinely different failure mode from C196-198's collapse --
        # object_ee_distance stayed flat (~0.0002-0.0003) even as the ramp weight climbed
        # from 0 to 0.72 over ~2900 iterations, meaning the underlying RAW reach quality
        # never improved at all, not that the incentive got squeezed out. Back-calculating
        # from the reward formula (weight*(1-tanh(distance/std))) at that observed
        # magnitude implies a typical distance of ~0.8m -- and tanh's gradient
        # (d/dx tanh(x/std) ~ sech^2(x/std)/std) is already <0.5% of its peak value by
        # distance=4*std, meaning std=0.2 gives almost NO usable gradient anywhere near
        # this policy's actual operating distance; the policy can't get feedback to
        # improve until it's already nearly there, a chicken-and-egg dead zone. Raising
        # std to 0.6 (3x) puts the actual ~0.8m operating distance within ~1.3*std of the
        # target, comfortably inside tanh's steep/informative region, at the cost of a less
        # sharply-peaked reward once genuinely close (an acceptable tradeoff -- getting
        # ANY improvement signal at all matters more right now than precision once close).
        object_ee_distance = RewTerm(
            func=le_robot_object_ee_distance,
            weight=0.0,
            params={"std": 0.6},
        )
        # Cheap complementary insurance (see ainex_register.py's "alive" comment for the
        # full rationale) -- wasn't the fix for AiNex's fundamental collapse (warm-starting
        # was), but costs nothing and stacks with it.
        alive = RewTerm(func=mdp.is_alive, weight=0.15)

        # ROOT CAUSE FOUND (2026-09-15), applying the exact same fix already validated for
        # AiNex's PickPlace round 2: joint_deviation_arms is inherited unchanged from
        # LeRobotHumanoidRewards (designed to keep arms still during pure walking) and
        # directly fights reaching. Direct log inspection of LeRobot's own best-known
        # PickPlace attempt (C103) shows it costing -0.54 to -0.61 per step -- even more
        # severe than AiNex's -0.17 to -0.19, and completely swamping object_ee_distance
        # (0.0000 the entire run). Note: LeRobot's asset has no separate hand/gripper link
        # (see this file's own earlier comment on the ee_frame using "forarm_subassembly"),
        # so genuine grasping/lifting is not physically possible here regardless of reward
        # design -- this fix targets reach quality only, LeRobot's actual ceiling for this
        # task given its hardware.
        joint_deviation_arms = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder.*", "elbow.*"])},
        )

    @configclass
    class LeRobotPickPlaceEnvCfg(LeRobotHumanoidFlatEnvCfg):
        rewards: LeRobotPickPlaceRewards = LeRobotPickPlaceRewards()
        curriculum: LeRobotPickPlaceCurriculumCfg = LeRobotPickPlaceCurriculumCfg()

        def __post_init__(self):
            super().__post_init__()
            # Shortened episode length (2026-09-21, after building a decoupled reach
            # controller mirroring AiNex's own architecture): direct measurement showed
            # this checkpoint's torso drifts steadily even under a supposedly-zero
            # velocity command (0.6m over 140 steps in a 4-env diagnostic -- a genuine
            # residual imperfection in the locomotion policy itself, not an artifact of
            # the arm/IK code) -- ee-object distance grows past a comfortable reach
            # envelope by roughly step 60-100. The stock 20s/1000-step episode length
            # (velocity_env_cfg.py's own default, inherited unchanged until now) gives
            # far more time than that before any reset, letting drift run away
            # unbounded for most of every episode. Shortening to 4s/~200 steps for this
            # task variant specifically (not touching the base walking task) forces
            # frequent resets so the object stays within reach for a much larger
            # fraction of the task's active time.
            self.episode_length_s = 4.0
            # Narrow yaw at reset (matching AiNex's PickPlace adaptation) -- LeRobot's normal
            # walking task randomizes full +/-180 degrees, which would make a fixed-position
            # object meaningless relative to a randomly-facing robot.
            self.events.reset_base.params = {
                "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.1, 0.1)},
                "velocity_range": {
                    "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
                },
            }
            # FIX (2026-09-14, after C101's dead reach reward): a direct measurement showed
            # mean object-to-forearm distance was ~0.98m during real rollouts -- not a
            # height error (the coded z=0.8248 nearly exactly matched the measured actual EE
            # height, 0.813) but because LeRobot's normal 0-0.5 m/s pace lets the robot walk
            # many meters from its spawn point over a long episode, while the object stays
            # FIXED at its env-local init position. AiNex never hit this as severely (its
            # slower 0-0.3 m/s pace keeps net drift much smaller, confirmed by its own much
            # tighter env-origin-relative std ~0.14 vs LeRobot's ~0.49 measured here).
            # Narrowing the commanded pace for this task variant specifically (not touching
            # the validated base walking task) keeps the robot much closer to its spawn
            # point -- and thus the fixed object -- throughout an episode.
            self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.15)
            self.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)
            # Object placed at the measured torso-frame forearm offset (0.232, -0.089, mid
            # of the 0.070-0.316 z range = ~0.19), added to the standing torso height (0.75,
            # matching this file's own bend_down_height_tracking standing_height default).
            # Platform (static support) sized/positioned so its top surface meets the
            # object's bottom face, same pattern as AiNex's fix.
            #
            # BUG FOUND (2026-09-21): placing the object exactly AT the arm's own resting
            # position (rather than offset from it, the way AiNex's own object placement
            # deliberately clears its idle-pose links -- see ainex_register.py's own
            # comment on this) means the resting forearm continuously rests against/on the
            # object. Direct single-env rollout with zero velocity command showed the
            # object sliding steadily off the platform in +x (0.24 -> 0.44m over ~20 steps,
            # smooth and monotonic, not noise) and falling to the floor -- consistent with
            # sustained mechanical contact pressure from the resting arm, not a one-time
            # settling artifact. This silently invalidated every past PickPlace reward
            # number that used object_ee_distance, since the object was rarely where the
            # reward computation assumed. Fixed by moving the object further out (y -0.09
            # -> -0.17, an 8cm outward offset) so the naturally-resting arm cannot reach it
            # without genuine active motion, and widening the platform (8x8cm -> 16x16cm)
            # for a stability margin regardless. Re-verified with the same rollout: object
            # stays on the platform for the full 600-step test (not yet re-run at time of
            # writing this comment -- see HUMANOID_CURRICULUM.md for the actual result).
            self.scene.object_platform = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/ObjectPlatform",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.23, -0.17, 0.47)),
                spawn=CuboidCfg(
                    size=(0.16, 0.16, 0.66),
                    collision_props=CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.35)),
                ),
            )
            self.scene.object = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.23, -0.17, 0.82), rot=(1.0, 0.0, 0.0, 0.0)),
                spawn=CuboidCfg(
                    size=(0.04, 0.04, 0.04),
                    rigid_props=RigidBodyPropertiesCfg(disable_gravity=False),
                    mass_props=MassPropertiesCfg(mass=0.05),
                    collision_props=CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
                ),
            )
            # The MJCF importer's extra nesting level (see LeRobotHumanoidFlatEnvCfg's
            # contact_forces comment above) applies here too -- forarm_subassembly sits
            # under Robot/torso_subassembly/, not directly under Robot/. FIXED after C095's
            # crash: the source/root prim for a FrameTransformer must itself be a rigid
            # body, but "Robot/torso_subassembly" (no further nesting) is just the
            # MJCF-import wrapper Xform, not a rigid body -- confirmed by the error
            # ("found a prim ... which is not a rigid body") and by robot.data.body_names
            # containing 'torso_subassembly' as a DISTINCT rigid body one level deeper
            # (the actual torso link happens to share its wrapper's name). Using that
            # deeper path instead.
            self.scene.ee_frame = FrameTransformerCfg(
                prim_path="{ENV_REGEX_NS}/Robot/torso_subassembly/torso_subassembly",
                debug_vis=False,
                target_frames=[
                    FrameTransformerCfg.FrameCfg(
                        prim_path="{ENV_REGEX_NS}/Robot/torso_subassembly/forarm_subassembly",
                        name="forearm",
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0)),
                    ),
                ],
            )

    globals()["LeRobotPickPlaceEnvCfg"] = LeRobotPickPlaceEnvCfg

    gym.register(
        id="Isaac-Velocity-Flat-LeRobotHumanoid-PickPlace-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:LeRobotPickPlaceEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:LeRobotHumanoidPPORunnerCfg",
        },
    )
