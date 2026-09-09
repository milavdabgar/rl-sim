"""Registers Isaac-Reach-SO101-v0: a reach task for the real SO-101 arm
(TheRobotStudio/SO-ARM100, MJCF vendored in assets/so101/), part of
Bhavin's Stage 1 SSIP pipeline-validation project. The arm pair validated
here is later physically handed off to become the LeRobot Humanoid's arms
(Aamir's project).

Built the same way as ainex/lerobot_humanoid: adapt a proven Isaac Lab
template (isaaclab_tasks.manager_based.manipulation.reach's OpenArm
single-arm reach config, itself the closest stock example -- a small
single 6/7-DOF desktop arm doing end-effector pose tracking) rather than
writing MDP logic from scratch. Robot asset and joint/body names are
SO-101-specific; reward/observation/command term DEFINITIONS are reused
unchanged from Isaac Lab's own manipulation.reach.mdp.

HONEST SCOPE NOTE: target-pose ranges below are a rough guess at SO-101's
reachable workspace from its link lengths in the MJCF (~0.35m total arm
span), not measured on the real rig. No table/mount prop is modeled (the
real rig clamps to a table edge) -- this is a bare-arm reach task on a
ground plane, a starting point, not a faithful desk mockup. There is no
prior MuJoCo reach-only Isaac Lab equivalent to port from as literally as
rlsim/rotary_pendulum_env.py let the pendulum port be -- rlsim/so101_env.py
is a different simulator's version of the same idea, adapted here rather
than ported line-for-line.

Zero modifications to vendored IsaacLab source.
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    _registered = True

    import os
    import gymnasium as gym

    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.utils import configclass
    import isaaclab.sim as sim_utils

    import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
    from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg, EventCfg
    from isaaclab_tasks.manager_based.manipulation.reach.config.openarm.unimanual.agents.rsl_rl_ppo_cfg import (
        OpenArmReachPPORunnerCfg,
    )

    so101_usd = os.path.expanduser(
        "~/code/rl-sim/experiments/campaign/so101_stable.usd"
    )

    SO101_CFG = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=so101_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={
                "shoulder_pan": 0.0,
                "shoulder_lift": 0.0,
                "elbow_flex": 0.0,
                "wrist_flex": 0.0,
                "wrist_roll": 0.0,
                "gripper": 0.0,
            },
        ),
        # No override needed: the MJCF importer spuriously tagged an
        # unconnected dummy prim ("worldBody") with ArticulationRootAPI in
        # addition to the real root at "shoulder/shoulder" (confirmed via
        # direct stage inspection: shoulder_pan's body0 targets the asset's
        # own top-level prim, not worldBody -- worldBody's own child had no
        # joints at all, a vestigial artifact of MJCF's <worldbody> tag).
        # Fixed by stripping ArticulationRootAPI from worldBody directly in
        # so101_stable.usd post-conversion (see fix_so101_worldbody.py) --
        # an explicit articulation_root_prim_path override here would
        # instead exclude shoulder_pan (its parent body sits above
        # whichever subtree gets declared as root).
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
                ],
                # Feetech STS3215 servos -- MJCF's own <position kp="300" kv="2.0">
                # gains carried over directly (real, not guessed; see
                # assets/so101/so_arm100/SO101/so101.xml).
                stiffness=300.0,
                damping=2.0,
            ),
        },
    )

    # Domain randomization, added (2026-09-10) for parity with the
    # pendulum's own DR variant -- proving the sim-to-real pipeline
    # tolerates realistic mass uncertainty is the actual point of Bhavin's
    # project, and neither testbed had this until tonight. +/-30% per
    # body, matching the same range already validated on the pendulum
    # (ported from rlsim/train_pendulum_dr.py).
    MASS_RANGE = (0.7, 1.3)

    @configclass
    class SO101DREventCfg(EventCfg):
        arm_scale_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw"],
                ),
                "mass_distribution_params": MASS_RANGE,
                "operation": "scale",
            },
        )

    @configclass
    class SO101ReachEnvCfg(ReachEnvCfg):
        def __post_init__(self):
            super().__post_init__()

            self.scene.robot = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
            # No table prop for this first pass -- see module docstring.
            self.scene.table = None

            self.commands.ee_pose.body_name = "gripper"
            self.commands.ee_pose.ranges.pos_x = (0.15, 0.30)
            self.commands.ee_pose.ranges.pos_y = (-0.15, 0.15)
            self.commands.ee_pose.ranges.pos_z = (0.05, 0.25)
            # DIAGNOSTIC, three-way comparison (2026-09-10): (1) fixed
            # pitch=pi/2 + default weight -0.1 -> 0.397-0.407m position
            # error; (2) same pitch, weight cut to -0.02 -> 0.238m (best);
            # (3) widened pitch range +/-0.6, weight back to -0.1 -> 0.377m
            # (barely better than #1, far worse than #2). This rules out
            # "pitch=pi/2 unreachable" as the mechanism -- widening the
            # range didn't help. The actual lever is the orientation
            # term's weight being too dominant relative to position
            # tracking, not the specific target value. Reverting to the
            # fixed target and keeping the validated low weight, not
            # guessing a fourth angle.
            import math as _math
            self.commands.ee_pose.ranges.pitch = (_math.pi / 2, _math.pi / 2)

            self.rewards.end_effector_position_tracking.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=["gripper"]
            )
            self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=["gripper"]
            )
            self.rewards.end_effector_orientation_tracking.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=["gripper"]
            )
            # -0.02 (vs template default -0.1): the validated fix from the
            # three-way comparison above -- see the pitch-range comment.
            self.rewards.end_effector_orientation_tracking.weight = -0.02

            self.actions.arm_action = mdp.JointPositionActionCfg(
                asset_name="robot",
                joint_names=[
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
                ],
                scale=0.5,
                use_default_offset=True,
            )

            self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=[
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
                ]
            )
            self.observations.policy.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=[
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
                ]
            )
            self.rewards.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=[
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
                ]
            )

    @configclass
    class SO101ReachPPORunnerCfg(OpenArmReachPPORunnerCfg):
        def __post_init__(self):
            if hasattr(super(), "__post_init__"):
                super().__post_init__()
            # OpenArm's stock config uses learning_rate=1e-2 -- 10x the H1/
            # Cartpole configs (1e-3) that both trained 1500+ iterations
            # without issue. rsl_rl's default "scalar" noise_std_type
            # stores the action std as a raw, unconstrained parameter (no
            # exp() floor), so a too-large adaptive-schedule step can drive
            # it negative -- confirmed root cause of a real crash
            # (RuntimeError: normal expects all elements of std >= 0.0) at
            # iteration ~2 of the first real training run. Matching the
            # proven-stable learning rate instead of guessing further.
            self.algorithm.learning_rate = 1.0e-3

    # Separate task ID, not added to SO101ReachEnvCfg directly -- same
    # reasoning as the pendulum's DR variant: preserves tonight's already-
    # validated baseline result as a fixed comparison point.
    @configclass
    class SO101ReachDREnvCfg(SO101ReachEnvCfg):
        events: SO101DREventCfg = SO101DREventCfg()

    globals()["SO101ReachEnvCfg"] = SO101ReachEnvCfg
    globals()["SO101ReachDREnvCfg"] = SO101ReachDREnvCfg
    globals()["SO101ReachPPORunnerCfg"] = SO101ReachPPORunnerCfg

    gym.register(
        id="Isaac-Reach-SO101-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:SO101ReachEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:SO101ReachPPORunnerCfg",
        },
    )

    gym.register(
        id="Isaac-Reach-SO101-DR-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:SO101ReachDREnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}:SO101ReachPPORunnerCfg",
        },
    )
