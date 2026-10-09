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
  Velocity-DesiLite-Humanoid-8108-v0         FULL 22-joint humanoid (upstream BHL humanoid: + 2 x 5-joint
                                             arms on the 5010 joint at 4.5 N·m), legs as the 8108 variant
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


# ---- gait-quality fixes (2026-09-29), from video review of C233/C235 ------------------------------
# (1) narrow stance / near-crossing feet at speed and in crouch -> humanoid-gym style feet-distance
#     penalty; (2) time-based bend target failed (the policy cannot see the clock, so it holds one
#     average crouch, C234/C235 hip range only 3-5 cm) -> a COMMANDED hip height the policy observes.
H_MIN, H_MAX, H_PERIOD_S = 0.33, 0.47, 4.0


def _hip_height(env, asset):
    hips = asset.find_bodies("leg_.*_hip_roll")[0]
    return asset.data.body_pos_w[:, hips, 2].mean(dim=1) - env.scene.env_origins[:, 2]


def _height_command(env):
    """Per-env target hip height, resampled uniformly in [H_MIN, H_MAX] at episode start and every
    H_PERIOD_S seconds (once per env step, guarded by the global step counter)."""
    import torch

    if not hasattr(env, "_desi_h_cmd"):
        env._desi_h_cmd = torch.full((env.num_envs,), H_MAX, device=env.device)
        env._desi_h_step = -1
    if env._desi_h_step != env.common_step_counter:
        env._desi_h_step = env.common_step_counter
        period = max(1, int(round(H_PERIOD_S / env.step_dt)))
        resample = (env.episode_length_buf % period) == 0
        n = int(resample.sum())
        if n:
            # optional curriculum (cfg.desi_h_ramp_steps > 0): the lowest commanded height eases from
            # H_MAX - 0.03 down to H_MIN linearly over that many env steps (shallow crouches first)
            ramp = getattr(env.cfg, "desi_h_ramp_steps", 0)
            frac = min(1.0, env.common_step_counter / ramp) if ramp else 1.0
            lo = (H_MAX - 0.03) - frac * ((H_MAX - 0.03) - H_MIN)
            env._desi_h_cmd[resample] = lo + (H_MAX - lo) * torch.rand(n, device=env.device)
    return env._desi_h_cmd


def obs_height_command(env, asset_cfg=None):
    return ((_height_command(env) - 0.40) * 5.0).unsqueeze(-1)


def track_height_command_exp(env, asset_cfg, std: float = 0.03):
    import torch

    err = _hip_height(env, env.scene[asset_cfg.name]) - _height_command(env)
    return torch.exp(-torch.square(err / std))


def feet_too_close(env, asset_cfg, min_dist: float = 0.10):
    """Lateral (base-frame y) distance between the feet below min_dist, in metres (penalty)."""
    import isaaclab.utils.math as math_utils
    import torch

    asset = env.scene[asset_cfg.name]
    feet = asset.find_bodies("leg_.*_ankle_roll")[0]
    rel_w = asset.data.body_pos_w[:, feet[0]] - asset.data.body_pos_w[:, feet[1]]
    rel_b = math_utils.quat_apply_inverse(asset.data.root_quat_w, rel_w)
    return torch.clamp(min_dist - rel_b[:, 1].abs(), min=0.0)


# ---- arm reaching (2026-10-05): first manipulation skill on the full humanoid ----------------------
# Right-hand target, expressed relative to the right shoulder in the robot's base frame, resampled per env
# every R_PERIOD_S seconds from a box in front of / below the shoulder; observed by the policy.
R_LO, R_HI, R_PERIOD_S = (0.08, -0.22, -0.30), (0.30, -0.02, 0.05), 4.0


def _reach_bodies(asset):
    if not hasattr(asset, "_desi_reach_ids"):
        try:
            hand = asset.find_bodies("arm_right_hand_link")[0][0]
        except Exception:
            hand = asset.find_bodies("arm_right_elbow_roll")[0][0]
        asset._desi_reach_ids = (asset.find_bodies("arm_right_shoulder_pitch")[0][0], hand)
    return asset._desi_reach_ids


def _reach_command(env):
    import torch

    if not hasattr(env, "_desi_r_cmd"):
        env._desi_r_cmd = torch.zeros(env.num_envs, 3, device=env.device)
        env._desi_r_step = -1
    if env._desi_r_step != env.common_step_counter:
        env._desi_r_step = env.common_step_counter
        period = max(1, int(round(R_PERIOD_S / env.step_dt)))
        resample = (env.episode_length_buf % period) == 0
        n = int(resample.sum())
        if n:
            lo = torch.tensor(R_LO, device=env.device); hi = torch.tensor(R_HI, device=env.device)
            env._desi_r_cmd[resample] = lo + (hi - lo) * torch.rand(n, 3, device=env.device)
    return env._desi_r_cmd


def _hand_rel_shoulder_b(env, asset):
    import isaaclab.utils.math as math_utils

    sh, hand = _reach_bodies(asset)
    rel_w = asset.data.body_pos_w[:, hand] - asset.data.body_pos_w[:, sh]
    return math_utils.quat_apply_inverse(asset.data.root_quat_w, rel_w)


def obs_reach_command(env, asset_cfg=None):
    return _reach_command(env) * 5.0


def track_reach_exp(env, asset_cfg, std: float = 0.06):
    import torch

    err = _hand_rel_shoulder_b(env, env.scene[asset_cfg.name]) - _reach_command(env)
    return torch.exp(-torch.square(err).sum(dim=1) / std ** 2)


def _upgrade_cfg(base_cls, strong_effort, knee_arm, ankle_arm, extra_kg, arms=False, shoulder_effort=None):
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
            if arms:
                # full humanoid: 10 arm joints on the standard 5010 joint (4.5 N·m, as upstream's 5010
                # arm actuator), upstream arm gains (kp 10, kd 2)
                self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
                    joint_names_expr=["arm_.*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow_pitch|elbow_roll)_joint"],
                    effort_limit=4.5, effort_limit_sim=4.5, velocity_limit=10.0, stiffness=10, damping=2,
                    armature=0.002)
                if shoulder_effort:
                    # hardware-accurate: D8108 on shoulder pitch (16 N·m, armature x4 like the knee upgrade)
                    self.scene.robot.actuators["arms"].joint_names_expr = [
                        "arm_.*_(shoulder_roll|shoulder_yaw|elbow_pitch|elbow_roll)_joint"]
                    self.scene.robot.actuators["shoulder_pitch"] = ImplicitActuatorCfg(
                        joint_names_expr=["arm_.*_shoulder_pitch_joint"], effort_limit=shoulder_effort,
                        effort_limit_sim=shoulder_effort, velocity_limit=10.0, stiffness=10, damping=2,
                        armature=0.008)
            # Stage-4-style skill: off by default (weight 0 changes nothing); enable per run with
            # env.rewards.bend_down_height.weight=-10.0 (LeRobot C070 recipe).
            self.rewards.bend_down_height = RewardTermCfg(
                func=bend_down_hip_height, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot")})
            # gait-quality fixes, off by default (weight 0): env.rewards.feet_too_close.weight=-5.0,
            # env.rewards.track_height_command.weight=1.0 (use the -HeightCmd task, which also adds the
            # commanded height to the policy observation)
            self.rewards.feet_too_close = RewardTermCfg(
                func=feet_too_close, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot"), "min_dist": 0.10})
            self.rewards.track_height_command = RewardTermCfg(
                func=track_height_command_exp, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot")})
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
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.utils import configclass

    base8108 = _upgrade_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, *VARIANTS["8108"])

    @configclass
    class DesiLiteBiped8108HeightCmdEnvCfg(base8108):
        def __post_init__(self):
            super().__post_init__()
            self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
            if hasattr(self.observations, "critic"):
                self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
            self.rewards.track_height_command.weight = 1.0
            self.rewards.feet_too_close.weight = -5.0

    globals()["DesiLiteBiped8108HeightCmdEnvCfg"] = DesiLiteBiped8108HeightCmdEnvCfg
    if "Velocity-DesiLite-Biped-8108-HeightCmd-v0" not in gym.registry:
        gym.register(
            id="Velocity-DesiLite-Biped-8108-HeightCmd-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": DesiLiteBiped8108HeightCmdEnvCfg,
                    "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg},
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


    # full 22-joint humanoid (legs = Amir's lower body, arms + torso = Neel's upper body, 2026-09-29)
    if "Velocity-DesiLite-Humanoid-8108-v0" not in gym.registry:
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import agents as h_agents
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import env_cfg as h_env_cfg
        cls = _upgrade_cfg(h_env_cfg.BerkeleyHumanoidLiteEnvCfg, *VARIANTS["8108"], arms=True)
        cls.__name__ = "DesiLiteHumanoid8108EnvCfg"
        globals()[cls.__name__] = cls
        gym.register(
            id="Velocity-DesiLite-Humanoid-8108-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": cls,
                    "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg},
        )

    # 2026-09-29 evening: hardware-accurate shoulders (D8108 on shoulder pitch, as in the v4 BOM) and the
    # commanded-height bend on the full humanoid
    if "Velocity-DesiLite-Humanoid-8108S-v0" not in gym.registry:
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import agents as h_agents
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import env_cfg as h_env_cfg
        hs = _upgrade_cfg(h_env_cfg.BerkeleyHumanoidLiteEnvCfg, *VARIANTS["8108"], arms=True, shoulder_effort=16.0)
        hs.__name__ = "DesiLiteHumanoid8108SEnvCfg"
        globals()[hs.__name__] = hs

        @configclass
        class DesiLiteHumanoid8108SHeightCmdEnvCfg(hs):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
                self.rewards.track_height_command.weight = 1.0
                self.rewards.feet_too_close.weight = -5.0

        globals()["DesiLiteHumanoid8108SHeightCmdEnvCfg"] = DesiLiteHumanoid8108SHeightCmdEnvCfg
        for tid, cfg in (("Velocity-DesiLite-Humanoid-8108S-v0", hs),
                         ("Velocity-DesiLite-Humanoid-8108S-HeightCmd-v0", DesiLiteHumanoid8108SHeightCmdEnvCfg)):
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg,
                                 "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: bend-down with a height curriculum (C269/C277/C278 plateaued at ~6% falls)
    if "Velocity-DesiLite-Humanoid-8108S-HeightCmdCurr-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108SHeightCmdCurrEnvCfg(DesiLiteHumanoid8108SHeightCmdEnvCfg):
            def __post_init__(self):
                super().__post_init__()
                # 24 env steps per PPO iteration; ramp over the first ~7000 of 12000 iterations
                self.desi_h_ramp_steps = 24 * 7000

        globals()["DesiLiteHumanoid8108SHeightCmdCurrEnvCfg"] = DesiLiteHumanoid8108SHeightCmdCurrEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-HeightCmdCurr-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SHeightCmdCurrEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: right-arm reaching while walking (full humanoid, final walking recipe)
    if "Velocity-DesiLite-Humanoid-8108S-Reach-v0" not in gym.registry:
        from isaaclab.managers import RewardTermCfg as _RT, SceneEntityCfg as _SE

        @configclass
        class DesiLiteHumanoid8108SReachEnvCfg(globals()["DesiLiteHumanoid8108SEnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.reach_command = ObservationTermCfg(func=obs_reach_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.reach_command = ObservationTermCfg(func=obs_reach_command)
                self.rewards.track_reach = _RT(func=track_reach_exp, weight=2.0, params={"asset_cfg": _SE("robot")})
                # arm-posture penalties would fight the reach: keep only a light one
                for k in ("joint_deviation_shoulder", "joint_deviation_elbow"):
                    if hasattr(self.rewards, k):
                        getattr(self.rewards, k).weight = -0.1
                self.rewards.feet_too_close.weight = -20.0
                self.rewards.feet_too_close.params["min_dist"] = 0.14

        globals()["DesiLiteHumanoid8108SReachEnvCfg"] = DesiLiteHumanoid8108SReachEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Reach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SReachEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: reach v2 -- C281 video: the NON-reaching left arm flailed because both arms' posture
    # penalties were relaxed. Relax only the right arm; keep the left arm at the upstream posture weight.
    if "Velocity-DesiLite-Humanoid-8108S-Reach2-v0" not in gym.registry:
        import isaaclab.envs.mdp as _mdp

        @configclass
        class DesiLiteHumanoid8108SReach2EnvCfg(DesiLiteHumanoid8108SReachEnvCfg):
            def __post_init__(self):
                super().__post_init__()
                for k, j in (("joint_deviation_shoulder", "arm_right_shoulder_.*"), ("joint_deviation_elbow", "arm_right_elbow_.*")):
                    getattr(self.rewards, k).params["asset_cfg"] = _SE("robot", joint_names=[j])
                self.rewards.joint_deviation_left_arm = _RT(
                    func=_mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": _SE("robot", joint_names=["arm_left_.*"])})

        globals()["DesiLiteHumanoid8108SReach2EnvCfg"] = DesiLiteHumanoid8108SReach2EnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Reach2-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SReach2EnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-07: crouch + reach (towards pick-and-place): reach v2 + commanded hip height (observed) with the
    # bend-down height curriculum, so the hand can be brought down to table / low-shelf height.
    if "Velocity-DesiLite-Humanoid-8108S-CrouchReach-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108SCrouchReachEnvCfg(DesiLiteHumanoid8108SReach2EnvCfg):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
                self.rewards.track_height_command.weight = 1.0
                self.desi_h_ramp_steps = 24 * 7000

        globals()["DesiLiteHumanoid8108SCrouchReachEnvCfg"] = DesiLiteHumanoid8108SCrouchReachEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-CrouchReach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SCrouchReachEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-09: push robustness (sim-to-real): random velocity kicks every 8-12 s, as in Berkeley's (disabled)
    # push_robot event; for the final walking recipe and for crouch + reach.
    import isaaclab.envs.mdp as _mdp2
    from isaaclab.managers import EventTermCfg as _ET

    def _with_push(base, name):
        @configclass
        class PushCfg(base):
            def __post_init__(self):
                super().__post_init__()
                self.events.push_robot = _ET(func=_mdp2.push_by_setting_velocity, mode="interval",
                                             interval_range_s=(8.0, 12.0),
                                             params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
        PushCfg.__name__ = name
        globals()[name] = PushCfg
        return PushCfg

    for tid, base in (("Velocity-DesiLite-Humanoid-8108S-Push-v0", globals()["DesiLiteHumanoid8108SEnvCfg"]),
                      ("Velocity-DesiLite-Humanoid-8108S-CrouchReachPush-v0", DesiLiteHumanoid8108SCrouchReachEnvCfg)):
        if tid not in gym.registry:
            cfg = _with_push(base, tid.replace("Velocity-", "").replace("-v0", "").replace("-", "") + "EnvCfg")
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg,
                                 "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})
