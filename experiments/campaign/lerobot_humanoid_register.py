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
    from isaaclab.utils import configclass
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg

    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
    from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
        LocomotionVelocityRoughEnvCfg,
        RewardsCfg,
    )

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
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.75),  # ~$2500 3D-printed full-size-ish biped, estimate not measured
            joint_pos={".*": 0.0},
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
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[
                    "anklex_.*", "ankley_.*", "hipx_.*", "hipy_.*", "hipz_.*", "knee_.*",
                ],
                stiffness=30.0,
                damping=3.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[
                    "elbow_.*", "shoulder1_.*", "shoulder2_.*", "shoulder3_.*",
                ],
                stiffness=80.0,
                damping=8.0,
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

    @configclass
    class LeRobotHumanoidFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
        rewards: LeRobotHumanoidRewards = LeRobotHumanoidRewards()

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

    @configclass
    class LeRobotHumanoidRecurrentPPORunnerCfg(H1FlatPPORunnerCfg):
        def __post_init__(self):
            super().__post_init__()
            self.experiment_name = "lerobot_humanoid_recurrent"
            # rnn_hidden_dim=64, rnn_num_layers=1 match official Unitree H1's own values.
            self.policy = RslRlPpoActorCriticRecurrentCfg(
                init_noise_std=self.policy.init_noise_std,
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
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.manager_based.locomotion.velocity.config.h1.agents.rsl_rl_ppo_cfg:H1FlatPPORunnerCfg"
            ),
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
