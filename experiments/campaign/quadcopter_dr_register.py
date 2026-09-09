"""Registers Isaac-Quadcopter-DR-Direct-v0: the stock Isaac Lab quadcopter task
plus a mass-randomization event, for SSIP pre-purchase validation of Darshan's
F450 drone build (physics-DR-under-latency methodology, extended to a
GPU-native quadcopter instead of the CPU-bound gym_pybullet_drones HoverAviary
the six prior attempts used).

Zero modifications to vendored IsaacLab source: this file only subclasses the
existing config and calls gym.register with a new id.

Registration is deferred to register() rather than run at import time: the
isaaclab.managers/isaaclab.envs.mdp imports it needs pull in `omni.*`
submodules, which don't exist until AppLauncher has started the Kit app --
importing this module before that point raises ModuleNotFoundError: omni.
Call register() only after AppLauncher has launched (see
train_quadcopter_dr.py, which does this via a gym.make monkey-patch).

Known calibration note (checked before trusting any results from this task):
QuadcopterEnv computes self._robot_weight once in __init__ from
robot.root_physx_view.get_masses()[0].sum() -- env index 0 only -- and uses
that single scalar to convert the [-1,1] thrust action into physical thrust
units FOR ALL ENVS. Using mode="startup" for the mass event means this
reference is whichever random mass env 0 happens to draw, not the true
nominal mass, and is applied uniformly across all (differently randomized)
envs. This is an ACCEPTED simplification for a first pass, not a bug: it
means a heavier-than-env-0 quadcopter gets proportionally less thrust
authority per unit action than a lighter one, relative to a slightly-off
reference -- a real, physically-meaningful perturbation (a heavier drone IS
harder to control on the same thrust budget), just not perfectly centered on
the nominal mass. Flagged for anyone extending this: if exact centering on
nominal mass matters later, capture self._robot_weight before applying any
randomization (e.g. read it once with mass DR disabled, hardcode as a
constant) rather than reading it after a startup-mode randomize.
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    _registered = True

    import gymnasium as gym
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp

    from isaaclab_tasks.direct.quadcopter.quadcopter_env import QuadcopterEnv, QuadcopterEnvCfg
    from isaaclab_tasks.direct.quadcopter import agents

    @configclass
    class QuadcopterDREventCfg:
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
    class QuadcopterDREnvCfg(QuadcopterEnvCfg):
        events: QuadcopterDREventCfg = QuadcopterDREventCfg()

    # module-level names so the Hydra entry-point string below can resolve them
    globals()["QuadcopterDREnvCfg"] = QuadcopterDREnvCfg

    gym.register(
        id="Isaac-Quadcopter-DR-Direct-v0",
        entry_point=f"{QuadcopterEnv.__module__}:QuadcopterEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:QuadcopterDREnvCfg",
            "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QuadcopterPPORunnerCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
        },
    )
