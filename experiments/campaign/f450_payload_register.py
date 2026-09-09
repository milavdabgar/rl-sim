"""Registers Isaac-F450-Payload-Direct-v0: same as Isaac-F450-Direct-v0
(f450_register.py) but on f450_with_payload.urdf/f450_payload_stable.usd,
which adds Darshan's actual payload mass to the frame's "body" link instead
of leaving it as a bare-frame model.

HONEST SCOPE NOTE: payload mass (1.192 kg total: Jetson Orin Nano ~0.25kg,
RealSense D435i 0.072kg [documented spec], Pixhawk+GPS+power ~0.18kg,
RPLiDAR ~0.19kg, 4S 5000mAh battery ~0.5kg) is ESTIMATED from typical specs
for these component categories, NOT verified against Darshan's actual BOM
part numbers. Modeled as a single point mass 0.05m above the body's own
origin (parallel-axis theorem) added to the existing body inertia -- not
each component's real separate position, which would need actual mount-
point CAD. Body mass goes from 0.5kg (bare) to 1.692kg; total drone mass
from ~1.15kg to ~2.34kg -- close to double, a real change to flight
dynamics, not a minor tweak. thrust_to_weight stays unchanged (1.9) since
QuadcopterEnv computes max thrust relative to the asset's actual current
mass, so the ratio remains meaningful at the new, heavier mass.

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
        "~/code/rl-sim/references/f450-quadcopter/urdf_flat/f450_payload_stable.usd"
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
        id="Isaac-F450-Payload-Direct-v0",
        entry_point=f"{QuadcopterEnv.__module__}:QuadcopterEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:F450EnvCfg",
            "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QuadcopterPPORunnerCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )
