"""The numpy ObsBuilder (robot runtime, MuJoCo check) must reproduce Quad5Env's observation exactly.

  PYTHONPATH=. venv-isaac/bin/python -m rlsim.quad5.tests.test_obs_parity
"""
import numpy as np
import torch

from ..env import Quad5Env
from ..obs_np import ObsBuilder
from ..params import QuadParams


def check(integral):
    env = Quad5Env(16, "cuda:0", randomize=False, seed=5, integral_obs=integral)
    env.goal_step_s = 1.0                            # exercise goal steps too
    builders = [ObsBuilder(QuadParams().max_rate, integral) for _ in range(16)]
    worst = 0.0
    g = torch.Generator(device="cuda:0").manual_seed(1)
    for t in range(300):
        for i, b in enumerate(builders):
            o = b.build(env.pos[i].cpu().numpy(), env.vel[i].cpu().numpy(), env.quat[i].cpu().numpy(),
                        env.rate[i].cpu().numpy(), env.goal[i].cpu().numpy(), float(env.goal_yaw[i]))
            worst = max(worst, float(np.abs(o - env.obs[i].cpu().numpy()).max()))
        a = torch.rand(16, 4, device="cuda:0", generator=g) * 0.4 - 0.2
        _, _, done, _ = env.step(a)
        for i, b in enumerate(builders):
            b.set_action(a[i].cpu().numpy())
            if done[i]:
                b.reset()
    assert worst < 1e-4, worst
    print(f"  integral={integral}: max |numpy - torch| = {worst:.2e} over 300 steps x 16 envs")


if __name__ == "__main__":
    check(False)
    check(True)
    print("ok")
