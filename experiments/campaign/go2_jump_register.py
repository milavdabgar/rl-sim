"""Registers Isaac-Velocity-Flat-UnitreeGo2-Jump-v0: a cross-check task for AiNex's jump
reward design (2026-09-15), NOT a new hardware target for this project. AiNex's own jump
investigation (9+ attempts, see HUMANOID_CURRICULUM.md) never produced a single genuine
airborne moment even with a freshly-researched, no-fixed-timing reward design
(jump_max_height_reward). Rather than keep guessing on AiNex alone, this reuses the exact
same reward function on Isaac Lab's own STOCK, already-registered Unitree Go2 quadruped
task (Isaac-Velocity-Flat-Unitree-Go2-v0) -- a real, well-torqued platform (DC motor
actuators, 23.5 Nm effort limit, explicitly used in published quadruped jump RL research) --
as a validation cross-check: if the SAME reward design produces genuine jumping on Go2, that
confirms the reward mechanism is sound and AiNex's own actuators/proportions are the real
constraint; if Go2 also fails to jump, that points back at the reward implementation itself.

Zero modifications to vendored IsaacLab source -- only extends the stock Go2 config the
same way ainex_register.py/lerobot_humanoid_register.py extend H1's.
"""

_registered = False


def register():
    global _registered
    if _registered:
        return
    _registered = True

    import torch
    import gymnasium as gym
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils import configclass

    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
        UnitreeGo2FlatPPORunnerCfg,
    )

    # Direct port of ainex_register.py's jump_max_height_reward -- see that file's own
    # extensive comment for the full rationale (researched published quadruped-jump RL
    # work rather than continuing to guess after AiNex's 9 failed phase-locked attempts).
    # Only the foot body pattern and standing height differ (Go2's own values).
    def jump_max_height_reward(
        env,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        standing_height: float = 0.4,
        contact_force_threshold: float = 10.0,
    ):
        asset = env.scene[asset_cfg.name]
        contact_sensor = env.scene.sensors[sensor_cfg.name]

        if not hasattr(env, "_jump_running_max_height"):
            env._jump_running_max_height = torch.zeros(env.num_envs, device=env.device)
            env._jump_was_airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        just_reset = env.episode_length_buf == 0
        env._jump_running_max_height[just_reset] = 0.0
        env._jump_was_airborne[just_reset] = False

        forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
        total_force = torch.sum(torch.norm(forces, dim=-1), dim=-1)
        is_airborne = total_force < contact_force_threshold

        height_above_standing = torch.clamp(asset.data.root_pos_w[:, 2] - standing_height, min=0.0)

        candidate_max = torch.where(is_airborne, height_above_standing, env._jump_running_max_height)
        new_max = torch.maximum(env._jump_running_max_height, candidate_max)
        reward = new_max - env._jump_running_max_height
        env._jump_running_max_height = new_max

        landed = env._jump_was_airborne & (~is_airborne)
        env._jump_running_max_height[landed] = 0.0
        env._jump_was_airborne = is_airborne.clone()

        return reward

    globals()["jump_max_height_reward"] = jump_max_height_reward

    @configclass
    class UnitreeGo2JumpEnvCfg(UnitreeGo2FlatEnvCfg):
        def __post_init__(self):
            super().__post_init__()
            # Disabled by default (weight=0.0), only active when a curriculum experiment
            # explicitly overrides the weight -- additive on top of the stock, already-
            # validated Go2 walking config, same principle used throughout this project.
            self.rewards.jump_max_height = RewTerm(
                func=jump_max_height_reward,
                weight=0.0,
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                    "standing_height": 0.4,
                    "contact_force_threshold": 10.0,
                },
            )

    globals()["UnitreeGo2JumpEnvCfg"] = UnitreeGo2JumpEnvCfg

    gym.register(
        id="Isaac-Velocity-Flat-UnitreeGo2-Jump-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}:UnitreeGo2JumpEnvCfg",
            "rsl_rl_cfg_entry_point": (
                "isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg:"
                "UnitreeGo2FlatPPORunnerCfg"
            ),
        },
    )
