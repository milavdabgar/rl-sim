"""Quarantine per-env PhysX blow-ups before they reach PPO (installed by train_custom.py).

Why (2026-09-27): C209 (iter 3857) and C175 diverged because ONE env's physics exploded --
the episode-mean Episode_Reward/dof_acc_l2 hit -3.7e16 and ang_vel_xy_l2 -2.8e14 (C175:
ang_vel_xy_l2 -2.1e18). That single reward made the value loss inf, the update corrupted the
network, and every later iteration was NaN. The learning rate was low and flat at the time
(1.1e-4), so this is a simulator instability, not a PPO hyperparameter problem.

Fix: after every env step, any env whose reward or observations are non-finite or absurdly large
is reset in-sim, its reward is zeroed, and it is reported as done, so PPO never bootstraps
through the exploded state. Healthy per-step rewards here are O(0.1) and scaled observations
O(10), so the thresholds leave three-plus orders of magnitude of headroom. Each event prints a
[PHYSICS-GUARD] line (grep-able afterwards).
"""
import os

import torch

REW_MAX = float(os.environ.get("PHYSICS_GUARD_REW_MAX", "1e3"))
OBS_MAX = float(os.environ.get("PHYSICS_GUARD_OBS_MAX", "1e4"))
# Test hook: mark env 0 as blown up on this global step (verifies the reset path end to end).
_TEST_STEP = int(os.environ.get("PHYSICS_GUARD_TEST_STEP", "-1"))


def _bad_rows(t: torch.Tensor, limit: float) -> torch.Tensor:
    t = t.reshape(t.shape[0], -1)
    return (~torch.isfinite(t) | (t.abs() > limit)).any(dim=1)


def install():
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from tensordict import TensorDict

    orig_step = RslRlVecEnvWrapper.step
    state = {"steps": 0, "events": 0}

    def guarded_step(self, actions):
        obs, rew, dones, extras = orig_step(self, actions)
        bad = ~torch.isfinite(rew) | (rew.abs() > REW_MAX)
        for v in obs.values():
            bad |= _bad_rows(v, OBS_MAX)
        if state["steps"] == _TEST_STEP:
            bad[0] = True
        state["steps"] += 1
        if bad.any():
            ids = bad.nonzero(as_tuple=False).squeeze(-1)
            env = self.unwrapped
            state["events"] += 1
            print(
                f"[PHYSICS-GUARD] step {state['steps']}: reset {ids.numel()} env(s) {ids[:8].tolist()} "
                f"(max|rew|={rew[ids].abs().nan_to_num(float('inf')).max().item():.3g}); total events {state['events']}",
                flush=True,
            )
            env._reset_idx(ids)
            env.scene.write_data_to_sim()
            env.sim.forward()
            obs = TensorDict(env.observation_manager.compute(), batch_size=[self.num_envs])
            rew = torch.where(bad, torch.zeros_like(rew), rew)
            dones = dones.clone()
            dones[ids] = 1
            if "time_outs" in extras:
                extras["time_outs"] = extras["time_outs"].clone()
                extras["time_outs"][ids] = False
        return obs, rew, dones, extras

    RslRlVecEnvWrapper.step = guarded_step
