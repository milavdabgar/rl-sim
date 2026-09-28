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
