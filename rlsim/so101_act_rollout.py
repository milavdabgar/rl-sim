"""Run a LeRobot policy (ACT, diffusion, ...) trained on the sim dataset (rlsim.so101_record_sim_dataset) back in the SO-101 sim: the
rehearsal of `lerobot-record --policy.path=...` on the real arm. Reports the success rate and saves a front+top clip.

  venv-lerobot/bin/python -m rlsim.so101_act_rollout runs/act_so101_sim/checkpoints/last/pretrained_model \
      --episodes 50 --video results/videos/so101_act_sim.mp4
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rlsim.so101_pickplace_env  # noqa: E402,F401
from rlsim.so101_record_sim_dataset import CAMERAS, STRIDE, TASK, Cameras, _physics_dr  # noqa: E402


def main():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="pretrained_model directory from lerobot-train")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=10_000, help="episode seeds start here (the dataset used 0..)")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--video", default=None, help="mp4 of the first 5 episodes")
    ap.add_argument("--visual-dr", action="store_true", help="randomized lighting / cameras / colours (so101_visual_dr)")
    ap.add_argument("--physics-dr", action="store_true", help="randomized cube / servos / gripper / delay (so101_physics_dr)")
    a = ap.parse_args()
    policy = get_policy_class(PreTrainedConfig.from_pretrained(a.policy).type).from_pretrained(a.policy).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.policy)
    env = gym.make("SO101PickPlace-v0", max_episode_steps=100_000)
    cams, frames, ok, grasped = Cameras(env, a.visual_dr), [], 0, 0
    pdr = _physics_dr(env, a.physics_dr)
    for ep in range(a.episodes):
        env.reset(seed=a.seed + ep)
        cams.episode(a.seed + ep)
        if pdr:
            pdr.episode(a.seed + ep)
        u, success, act = env.unwrapped, False, None
        policy.reset()
        for i in range(int(a.seconds * 100)):           # 100 Hz control, the policy at 25 Hz holds its target
            if i % STRIDE == 0:
                img = cams()
                obs = {"observation.state": torch.tensor(u.data.qpos[28:34], dtype=torch.float32)[None], "task": [TASK]}
                for k, v in img.items():
                    obs[f"observation.images.{k}"] = torch.from_numpy(v).permute(2, 0, 1)[None].float() / 255
                with torch.no_grad():
                    act = post(policy.select_action(pre(obs)))
                act = act[0].cpu().numpy() if torch.is_tensor(act) else np.asarray(act["action"][0])
                if a.video and ep < 5:
                    frames.append(np.hstack([img[k] for k in CAMERAS]))
            _, _, term, _, info = env.step(pdr.act(act) if pdr else act)
            success |= info["success"]
            if term:
                break
        ok += success
        grasped += u._ever_grasped
        print(f"episode {ep}: {'success' if success else 'fail'} grasped={u._ever_grasped}", flush=True)
    print(f"success {ok}/{a.episodes}, grasped {grasped}/{a.episodes}")
    if a.video:
        import imageio
        os.makedirs(os.path.dirname(a.video) or ".", exist_ok=True)
        imageio.mimsave(a.video, frames, fps=25)


if __name__ == "__main__":
    main()
