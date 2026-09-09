"""Registers Isaac-F450-Direct-v0: reuses Isaac Lab's stock QuadcopterEnv
logic unchanged (thrust/moment control, position-tracking reward) but swaps
the asset from the generic Crazyflie proxy to a real F450 frame model
(NishanthARao/ROS-Quadcopter-Simulation, xacro-flattened, root link renamed
base_link1 -> body to match QuadcopterEnv's hardcoded find_bodies("body")
lookup -- see f450-quadcopter/urdf_flat/f450_fixed.urdf).

HONEST SCOPE NOTE (checked before trusting this for real hardware decisions):
this is the bare F450 frame + motors + props (~1.15 kg), matching the source
community URDF's mass/inertia values exactly (verified by inspection). It does
NOT include Darshan's actual payload (Jetson Orin Nano, RealSense D435i,
Pixhawk+GPS+power module, RPLiDAR, battery) -- a real build's mass, CG, and
inertia will differ meaningfully from this model. Mass-DR range below is set
wide partly to compensate for this unmodeled payload uncertainty, not just
motor/battery wear -- treat any trained policy as a starting point requiring
real-hardware validation and re-tuning, not a finished sim-to-real result.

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
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg
    from isaaclab.actuators import ImplicitActuatorCfg

    from isaaclab_tasks.direct.quadcopter.quadcopter_env import QuadcopterEnv, QuadcopterEnvCfg
    from isaaclab_tasks.direct.quadcopter import agents

    f450_usd = os.path.expanduser(
        "~/code/rl-sim/references/f450-quadcopter/urdf_flat/f450_stable.usd"
    )

    F450_CFG = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f450_usd,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        articulation_root_prim_path="/body",
        actuators={"dummy": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
    )

    @configclass
    class F450DREventCfg:
        robot_scale_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="body"),
                "mass_distribution_params": (1.0, 1.0),  # overridden via Hydra CLI per run
                "operation": "scale",
            },
        )

    @configclass
    class F450EnvCfg(QuadcopterEnvCfg):
        robot: ArticulationCfg = F450_CFG.replace(prim_path="/World/envs/env_.*/Robot")
        events: F450DREventCfg = F450DREventCfg()
        thrust_to_weight = 1.9
        moment_scale = 0.01

    globals()["F450EnvCfg"] = F450EnvCfg

    gym.register(
        id="Isaac-F450-Direct-v0",
        entry_point=f"{QuadcopterEnv.__module__}:QuadcopterEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:F450EnvCfg",
            "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QuadcopterPPORunnerCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )
