"""Berkeley Humanoid Lite biped tasks + "Desi-Lite" variants (Indian-retail actuators).

Stage 0 of planning/desi-biped/DESIGN.md: before buying anything, check in simulation whether the
BHL 12-DOF biped still learns to walk when each joint is limited to what the Indian actuator
(5010 360KV motor + 15:1 printed cycloid + ST B-G431B-ESC1 at its 20 A limit) can deliver.
Torque estimate: Kt ~= 8.27/KV = 0.023 N·m/A -> 0.023 x 20 A x 15 x ~0.9 eff = ~6.2 N·m peak;
continuous (thermal, ~15 A) ~4.7 N·m.

Tasks registered (BHL's own biped env/agent unchanged except the actuator limits):
  Velocity-Berkeley-Humanoid-Lite-Biped-v0   upstream reference: effort 6 N·m, vel 10 rad/s
  Velocity-DesiLite-Biped-6Nm-v0             Indian actuator, peak estimate (6 N·m)
  Velocity-DesiLite-Biped-4p5Nm-v0           Indian actuator, pessimistic/continuous (4.5 N·m)
  Velocity-DesiLite-Biped-3p5Nm-v0           stress test: where does walking break? (3.5 N·m)
  Velocity-DesiLite-Biped-8108-v0            4.5 N·m + D8108 on knee/ankle pitch (16 N·m, +0.3 kg each)
  Velocity-DesiLite-Biped-25to1-v0           4.5 N·m + 25:1 cycloid on knee/ankle pitch (7.5 N·m)
Upstream code: references/berkeley-humanoid-lite (MIT), loaded from source via sys.path (not
pip-installed, so the training venv is untouched).
"""
import os
import sys

BHL = os.path.expanduser("~/code/rl-sim/references/berkeley-humanoid-lite/source")
for sub in ("berkeley_humanoid_lite", "berkeley_humanoid_lite_assets"):
    p = os.path.join(BHL, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def _desi_cfg(base_cls, effort):
    from isaaclab.utils import configclass

    @configclass
    class DesiCfg(base_cls):
        def __post_init__(self):
            super().__post_init__()
            for act in self.scene.robot.actuators.values():
                act.effort_limit = effort
                act.effort_limit_sim = effort

    DesiCfg.__name__ = f"DesiLiteBiped{str(effort).replace('.', 'p')}NmEnvCfg"
    return DesiCfg


# Upgrade variants for the 4 torque-starved joints (knee pitch + ankle pitch), from the C221 torque
# measurement (results_desi/torque_C221.json): at 6 N·m those joints are pinned at the limit 10-14% of
# the time with p99 demand 13-15 N·m, while hips/ankle-roll stay below ~7 N·m.
#   8108:  Robu Pro-Range D8108 100KV (Rs 9,239, in stock) on those 4 joints, 15:1 cycloid:
#          Kt ~= 8.27/100 = 0.083 N·m/A -> 0.083 x 15 A x 15 x 0.9 ~= 16.8 N·m continuous -> 16 N·m;
#          rotor inertia ~4x the 5010 -> armature x4; +0.3 kg per motor+housing on the parent link.
#   25to1: same 5010 motor, 25:1 printed cycloid on those 4 joints: 0.023 x 15 A x 25 x 0.9 ~= 7.8 N·m
#          -> 7.5 N·m; reflected inertia x (25/15)^2 = 2.8; no mass change.
# All other joints stay at the Desi-Lite pessimistic 4.5 N·m.
STRONG = ["leg_.*_knee_pitch_joint", "leg_.*_ankle_pitch_joint"]
VARIANTS = {  # name: (strong effort, knee armature, ankle-pitch armature, extra kg on parent links)
    "8108": (16.0, 0.028, 0.008, 0.3),
    "25to1": (7.5, 0.019, 0.0056, 0.0),
    # weight-uncertainty check: Robu's D8108 page lists both 297 g and 620 g; +0.55 kg per upgraded
    # joint covers the heavy case (motor + larger printed housing)
    "8108heavy": (16.0, 0.028, 0.008, 0.55),
}


def bend_down_hip_height(env, asset_cfg, standing_height: float = 0.45, crouch_height: float = 0.33,
                         period: float = 4.0):
    """LeRobot's bend-down reward (C065/C070) ported to the biped: squared error between the mean hip
    height and a cosine target easing standing -> crouch -> standing every `period` s.
    Uses the hip_roll links, not the "base" body: this USD's base-body origin sits near the ground
    (measured: base z -0.09 m, hips 0.45 m, feet 0.05 m while the C228 policy walks)."""
    import math

    import torch

    asset = env.scene[asset_cfg.name]
    hips = asset.find_bodies("leg_.*_hip_roll")[0]
    z = asset.data.body_pos_w[:, hips, 2].mean(dim=1) - env.scene.env_origins[:, 2]
    t = env.episode_length_buf.float() * env.step_dt
    blend = 0.5 * (1.0 + torch.cos(2.0 * math.pi * t / period))
    return torch.square(z - (crouch_height + blend * (standing_height - crouch_height)))


def _upgrade_cfg(base_cls, strong_effort, knee_arm, ankle_arm, extra_kg):
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp

    @configclass
    class UpgradeCfg(base_cls):
        def __post_init__(self):
            super().__post_init__()
            common = dict(velocity_limit=10.0, stiffness=20, damping=2)
            self.scene.robot.actuators = {
                "hips": ImplicitActuatorCfg(joint_names_expr=["leg_.*_hip_(roll|yaw|pitch)_joint"],
                                            effort_limit=4.5, effort_limit_sim=4.5, armature=0.007, **common),
                "ankle_roll": ImplicitActuatorCfg(joint_names_expr=["leg_.*_ankle_roll_joint"],
                                                  effort_limit=4.5, effort_limit_sim=4.5, armature=0.002, **common),
                "knees": ImplicitActuatorCfg(joint_names_expr=["leg_.*_knee_pitch_joint"],
                                             effort_limit=strong_effort, effort_limit_sim=strong_effort,
                                             armature=knee_arm, **common),
                "ankle_pitch": ImplicitActuatorCfg(joint_names_expr=["leg_.*_ankle_pitch_joint"],
                                                   effort_limit=strong_effort, effort_limit_sim=strong_effort,
                                                   armature=ankle_arm, **common),
            }
            # Stage-4-style skill: off by default (weight 0 changes nothing); enable per run with
            # env.rewards.bend_down_height.weight=-10.0 (LeRobot C070 recipe).
            self.rewards.bend_down_height = RewardTermCfg(
                func=bend_down_hip_height, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot")})
            if extra_kg:
                # knee motor lives in the thigh (hip_pitch link), ankle-pitch motor in the shin (knee_pitch link)
                self.events.upgrade_motor_mass = EventTermCfg(
                    func=mdp.randomize_rigid_body_mass, mode="startup",
                    params={"asset_cfg": SceneEntityCfg("robot", body_names=["leg_.*_hip_pitch", "leg_.*_knee_pitch"]),
                            "mass_distribution_params": (extra_kg, extra_kg), "operation": "add"})

    return UpgradeCfg


def register():
    import gymnasium as gym
    import berkeley_humanoid_lite.tasks  # noqa: F401  registers Velocity-Berkeley-Humanoid-Lite-Biped-v0
    from berkeley_humanoid_lite.tasks.locomotion.velocity.config.biped import agents, env_cfg

    for name, effort in (("6Nm", 6.0), ("4p5Nm", 4.5), ("3p5Nm", 3.5)):
        tid = f"Velocity-DesiLite-Biped-{name}-v0"
        if tid in gym.registry:
            continue
        globals()[f"DesiLiteBiped{name}EnvCfg"] = _desi_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, effort)
        gym.register(
            id=tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": globals()[f"DesiLiteBiped{name}EnvCfg"],
                "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg,
            },
        )
    for name, args in VARIANTS.items():
        tid = f"Velocity-DesiLite-Biped-{name}-v0"
        if tid in gym.registry:
            continue
        cls = _upgrade_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, *args)
        cls.__name__ = f"DesiLiteBiped{name}EnvCfg"
        globals()[cls.__name__] = cls
        gym.register(
            id=tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": cls,
                "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg,
            },
        )
