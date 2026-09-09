"""Registers Isaac-RotaryPendulum-Direct-v0: the Furuta (rotary inverted)
pendulum, Bhavin's Stage 1 SSIP testbed and this roadmap's pipeline-
validation project -- the other three (F450, AiNex, LeRobot humanoid) are
betting on the sim-to-real methodology this project exists to prove out.

This is NOT a config swap onto a stock Isaac Lab template (unlike
ainex/f450/lerobot_humanoid): no stock task matches a fixed-base 2-DOF
rotary pendulum, so this is a small custom DirectRLEnv. Its action
integration, observation encoding, reward form, and "no hard-stop
termination" design are NOT invented here -- they are ported as literally
as possible from rlsim/rotary_pendulum_env.py, the already-validated
MuJoCo implementation (itself built from the real hardware's CAD + sysID
data in references/rotary-inverted-pendulum). The point of this port is
GPU-parallel domain randomization on the RTX 5080, not a redesign.

HONEST SCOPE NOTE: the real rig's motor runs in firmware acceleration
mode via an AccelStepper motion planner (see rotary_pendulum_real_interface.py's
module docstring) -- this env reproduces that by integrating commanded
accel -> velocity -> position host-side, same as the MuJoCo env, then
driving a stiff position actuator on the arm joint. Actuator kp/kv here
are a first-pass approximation of the MuJoCo env's critically-damped
formula (kp=1000, kv=2*sqrt(kp*I_motor_joint)), not re-derived per-episode
under domain randomization -- that refinement is a follow-up, not done
here. Domain randomization ranges are not yet added (this first pass
proves the port works); see rlsim/train_pendulum_dr.py for the ranges to
port next.

Zero modifications to vendored IsaacLab source.
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    _registered = True

    import math
    import os
    from collections.abc import Sequence

    import gymnasium as gym
    import torch

    import isaaclab.sim as sim_utils
    import isaaclab.envs.mdp as mdp
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
    from isaaclab.utils import configclass
    from isaaclab.utils.math import sample_uniform

    pendulum_usd = os.path.expanduser(
        "~/code/rl-sim/experiments/campaign/pendulum_stable.usd"
    )

    # Ported constants -- see rlsim/rotary_pendulum_env.py module + inline
    # comments for the sysID/CAD provenance of each value.
    CONTROL_FREQ_HZ = 50.0
    CONTROL_DT = 1.0 / CONTROL_FREQ_HZ
    PHYSICS_TIMESTEP = 0.001
    DECIMATION = round(CONTROL_DT / PHYSICS_TIMESTEP)  # 20
    EPISODE_LENGTH_S = 8.0

    MOTOR_SAFE_LIMIT_RAD = math.radians(125.0)
    MAX_ACCEL_RAD_S2 = 150.0
    MAX_VELOCITY_RAD_S = 3.5

    K_PEN_VEL = 0.001
    K_MOTOR_POS = 0.5
    K_MOTOR_VEL = 0.005
    K_ACTION = 0.20

    UPRIGHT_RESET_FRAC = 0.3

    PENDULUM_CFG = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=pendulum_usd,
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
            joint_pos={"base_to_arm": 0.0, "arm_to_pendulum": 0.0},
        ),
        actuators={
            # Stiff position actuator modelling the real rig's stepper +
            # AccelStepper motion planner (see rotary_pendulum_env.py's
            # build_mjcf: kp=1000, kv critically-damped against the
            # reflected motor-axis inertia -- ~7.8e-5 kg*m^2 here, computed
            # from the URDF's arm izz + parallel-axis term, a fixed
            # nominal value rather than the MuJoCo env's per-episode DR-
            # aware recompute).
            "motor": ImplicitActuatorCfg(
                joint_names_expr=["base_to_arm"],
                stiffness=1000.0,
                damping=2.0 * math.sqrt(1000.0 * 7.8e-5),
            ),
            # Free-swinging joint -- tiny viscous friction only, matching
            # sysid_params.json's measured 9.899e-6 N*m*s (real, not
            # guessed; see rotary_pendulum_env.py's citation).
            "pendulum_joint": ImplicitActuatorCfg(
                joint_names_expr=["arm_to_pendulum"],
                stiffness=0.0,
                damping=9.899e-6,
            ),
        },
    )

    # Domain randomization ranges ported directly from
    # rlsim/train_pendulum_dr.py (MASS_RANGE only -- the validated MuJoCo DR
    # sweep also covered damping/friction/gear/action-latency, but those
    # need either non-existent Isaac Lab EventTerms or custom env changes;
    # mass DR alone is the well-supported, direct port and the highest-
    # value single lever). +/-30% on both bodies independently (not a
    # single shared scale), matching the original range's per-body
    # semantics.
    MASS_RANGE = (0.7, 1.3)

    @configclass
    class RotaryPendulumDREventCfg:
        arm_scale_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="arm"),
                "mass_distribution_params": MASS_RANGE,
                "operation": "scale",
            },
        )
        pendulum_scale_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="pendulum"),
                "mass_distribution_params": MASS_RANGE,
                "operation": "scale",
            },
        )

    @configclass
    class RotaryPendulumEnvCfg(DirectRLEnvCfg):
        decimation = DECIMATION
        episode_length_s = EPISODE_LENGTH_S
        action_space = 1
        observation_space = 5
        state_space = 0

        sim: SimulationCfg = SimulationCfg(dt=PHYSICS_TIMESTEP, render_interval=DECIMATION)

        robot_cfg: ArticulationCfg = PENDULUM_CFG.replace(prim_path="/World/envs/env_.*/Robot")
        motor_dof_name = "base_to_arm"
        pendulum_dof_name = "arm_to_pendulum"

        scene: InteractiveSceneCfg = InteractiveSceneCfg(
            num_envs=4096, env_spacing=1.0, replicate_physics=True, clone_in_fabric=True
        )

    # Separate task ID rather than adding events to RotaryPendulumEnvCfg
    # directly -- preserves tonight's already-completed baseline result as
    # a fixed comparison point rather than silently changing what
    # "Isaac-RotaryPendulum-Direct-v0" means.
    @configclass
    class RotaryPendulumDREnvCfg(RotaryPendulumEnvCfg):
        events: RotaryPendulumDREventCfg = RotaryPendulumDREventCfg()

    class RotaryPendulumEnv(DirectRLEnv):
        cfg: RotaryPendulumEnvCfg

        def __init__(self, cfg: RotaryPendulumEnvCfg, render_mode: str | None = None, **kwargs):
            super().__init__(cfg, render_mode, **kwargs)

            self._motor_dof_idx, _ = self.robot.find_joints(self.cfg.motor_dof_name)
            self._pendulum_dof_idx, _ = self.robot.find_joints(self.cfg.pendulum_dof_name)

            self.joint_pos = self.robot.data.joint_pos
            self.joint_vel = self.robot.data.joint_vel

            # Host-side motion-planner integrator state (mirrors the real
            # firmware's AccelStepper accel->vel->pos integration, and
            # rotary_pendulum_env.py's step() doing the same host-side).
            self._motor_vel_target = torch.zeros(self.num_envs, device=self.device)
            self._motor_pos_target = torch.zeros(self.num_envs, device=self.device)

        def _setup_scene(self):
            self.robot = Articulation(self.cfg.robot_cfg)
            spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
            self.scene.clone_environments(copy_from_source=False)
            if self.device == "cpu":
                self.scene.filter_collisions(global_prim_paths=[])
            self.scene.articulations["robot"] = self.robot
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)

        def _pre_physics_step(self, actions: torch.Tensor) -> None:
            self.actions = torch.clamp(actions.clone().squeeze(-1), -1.0, 1.0)

            commanded_accel = self.actions * MAX_ACCEL_RAD_S2
            self._motor_vel_target = torch.clamp(
                self._motor_vel_target + commanded_accel * CONTROL_DT,
                -MAX_VELOCITY_RAD_S, MAX_VELOCITY_RAD_S,
            )
            self._motor_pos_target = torch.clamp(
                self._motor_pos_target + self._motor_vel_target * CONTROL_DT,
                -MOTOR_SAFE_LIMIT_RAD, MOTOR_SAFE_LIMIT_RAD,
            )

        def _apply_action(self) -> None:
            self.robot.set_joint_position_target(
                self._motor_pos_target.unsqueeze(-1), joint_ids=self._motor_dof_idx
            )

        def _get_theta(self) -> torch.Tensor:
            raw = self.joint_pos[:, self._pendulum_dof_idx[0]]
            # wrap_to_pi(raw - pi): theta=0 upright, matching
            # rotary_pendulum_env.py's _get_theta exactly.
            shifted = raw - math.pi
            return torch.atan2(torch.sin(shifted), torch.cos(shifted))

        def _get_observations(self) -> dict:
            theta = self._get_theta()
            motor_pos = self.joint_pos[:, self._motor_dof_idx[0]]
            motor_vel = self.joint_vel[:, self._motor_dof_idx[0]]
            pen_vel = self.joint_vel[:, self._pendulum_dof_idx[0]]
            obs = torch.stack(
                [motor_pos, torch.sin(theta), torch.cos(theta), motor_vel, pen_vel], dim=-1
            )
            return {"policy": obs}

        def _get_rewards(self) -> torch.Tensor:
            theta = self._get_theta()
            motor_pos = self.joint_pos[:, self._motor_dof_idx[0]]
            motor_vel = self.joint_vel[:, self._motor_dof_idx[0]]
            pen_vel = self.joint_vel[:, self._pendulum_dof_idx[0]]

            cost = (
                theta ** 2
                + K_PEN_VEL * pen_vel ** 2
                + K_MOTOR_POS * motor_pos ** 2
                + K_MOTOR_VEL * motor_vel ** 2
                + K_ACTION * self.actions ** 2
            )
            return -cost

        def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
            self.joint_pos = self.robot.data.joint_pos
            self.joint_vel = self.robot.data.joint_vel

            time_out = self.episode_length_buf >= self.max_episode_length - 1
            # Deliberately no hard-stop termination -- matches
            # rotary_pendulum_env.py's module-documented design (a real
            # rig has no way to "terminate" mid-swing; only truncate).
            terminated = torch.zeros_like(time_out)
            return terminated, time_out

        def _reset_idx(self, env_ids: Sequence[int] | None):
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            super()._reset_idx(env_ids)

            n = len(env_ids)
            joint_pos = self.robot.data.default_joint_pos[env_ids]
            joint_vel = self.robot.data.default_joint_vel[env_ids]

            upright_mask = torch.rand(n, device=self.device) < UPRIGHT_RESET_FRAC
            pendulum_start = torch.where(
                upright_mask,
                math.pi + sample_uniform(-0.2, 0.2, (n,), self.device),
                sample_uniform(-0.05, 0.05, (n,), self.device),
            )
            joint_pos[:, self._pendulum_dof_idx[0]] = pendulum_start
            joint_pos[:, self._motor_dof_idx[0]] = 0.0
            joint_vel[:] = 0.0

            default_root_state = self.robot.data.default_root_state[env_ids]
            default_root_state[:, :3] += self.scene.env_origins[env_ids]

            self.joint_pos[env_ids] = joint_pos
            self.joint_vel[env_ids] = joint_vel
            self._motor_vel_target[env_ids] = 0.0
            self._motor_pos_target[env_ids] = 0.0

            self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
            self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

    globals()["RotaryPendulumEnvCfg"] = RotaryPendulumEnvCfg
    globals()["RotaryPendulumDREnvCfg"] = RotaryPendulumDREnvCfg
    globals()["RotaryPendulumEnv"] = RotaryPendulumEnv

    gym.register(
        id="Isaac-RotaryPendulum-Direct-v0",
        entry_point=f"{__name__}:RotaryPendulumEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:RotaryPendulumEnvCfg",
            "rl_games_cfg_entry_point": (
                "isaaclab_tasks.direct.cartpole.agents:rl_games_ppo_cfg.yaml"
            ),
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.direct.cartpole.agents.rsl_rl_ppo_cfg:CartpolePPORunnerCfg"
            ),
        },
    )

    gym.register(
        id="Isaac-RotaryPendulum-DR-Direct-v0",
        entry_point=f"{__name__}:RotaryPendulumEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:RotaryPendulumDREnvCfg",
            "rl_games_cfg_entry_point": (
                "isaaclab_tasks.direct.cartpole.agents:rl_games_ppo_cfg.yaml"
            ),
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.direct.cartpole.agents.rsl_rl_ppo_cfg:CartpolePPORunnerCfg"
            ),
        },
    )
