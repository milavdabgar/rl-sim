"""Record scripted SO-101 pick-and-place demos (rlsim.so101_scripted_demo) as a LeRobot dataset: the sim rehearsal of
`lerobot-record` with the leader arm (planning/GPU_PLAN_2026-11.md, S1). Only successful episodes are kept, as a
student would discard a fumbled demo. Runs in the LeRobot venv (Python 3.12):

  venv-lerobot/bin/python -m rlsim.so101_record_sim_dataset --episodes 100 --root data/so101_sim_pickplace
  venv-lerobot/bin/lerobot-train --dataset.repo_id=local/so101_sim_pickplace --dataset.root=data/so101_sim_pickplace \
      --policy.type=act --policy.push_to_hub=false --output_dir=runs/act_so101_sim ...

Frames: joint positions (rad) as observation.state, the demonstrator's 6 joint targets as action, front and top camera
images, 25 fps (every 4th 100 Hz control step).
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from rlsim.so101_scripted_demo import Demonstrator  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMERAS = {"front": "sideview", "top": "topview"}
W, H, FPS, STRIDE = 320, 240, 25, 4
TASK = "Pick up the red cube and put it in the bin."


def features():
    f = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
         "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}}
    for k in CAMERAS:
        f[f"observation.images.{k}"] = {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
    return f


class Cameras:
    def __init__(self, env, visual_dr=False):
        import mujoco
        self.u = env.unwrapped
        self.r = mujoco.Renderer(self.u.model, H, W)
        self.dr = None
        if visual_dr:                               # 2026-11-13: lighting / camera / colour randomization
            from rlsim.so101_visual_dr import VisualDR
            self.dr = VisualDR(self.u.model, list(CAMERAS.values()))

    def episode(self, seed):
        """Call after env.reset(seed=...): draws this episode's visual randomization (no-op without it)."""
        if self.dr is not None:
            self.dr.episode(seed)

    def __call__(self):
        out = {}
        for k, cam in CAMERAS.items():
            self.r.update_scene(self.u.data, camera=cam)
            out[k] = self.r.render().copy() if self.dr is None else self.dr.image(self.r.render())
        return out


def _physics_dr(env, on):
    if not on:
        return None
    from rlsim.so101_physics_dr import PhysicsDR
    return PhysicsDR(env.unwrapped.model)


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100, help="successful episodes to keep")
    ap.add_argument("--root", default="data/so101_sim_pickplace")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--visual-dr", action="store_true", help="randomize lighting, cameras, colours (so101_visual_dr)")
    ap.add_argument("--physics-dr", action="store_true", help="randomize cube, servos, gripper, delay (so101_physics_dr)")
    a = ap.parse_args()
    ds = LeRobotDataset.create("local/so101_sim_pickplace", FPS, features(), root=a.root, robot_type="so101_follower",
                               use_videos=True, image_writer_threads=4)
    # 2026-11-12: one video file per camera. At the default 200 MB rollover LeRobot 0.6.1 wrote a top-camera file
    # with undecodable AV1 packets (600 demos: training died in the DataLoader); the 300-demo set never rolled over.
    ds.meta.update_chunk_settings(video_files_size_in_mb=4000)
    env = gym.make("SO101PickPlace-v0", max_episode_steps=2000)
    cams, kept, tried = Cameras(env, a.visual_dr), 0, 0
    pdr = _physics_dr(env, a.physics_dr)
    while kept < a.episodes:
        env.reset(seed=a.seed + tried)
        cams.episode(a.seed + tried)
        if pdr:
            pdr.episode(a.seed + tried)
        tried += 1
        u, demo, success = env.unwrapped, Demonstrator(env), False
        for i, act in enumerate(demo.actions()):
            if i % STRIDE == 0:
                img = cams()
                frame = {"observation.state": u.data.qpos[28:34].astype(np.float32),
                         "action": np.asarray(act, dtype=np.float32), "task": TASK}
                frame.update({f"observation.images.{k}": v for k, v in img.items()})
                ds.add_frame(frame)
            _, _, term, _, info = env.step(pdr.act(act) if pdr else act)   # dataset keeps the commanded action
            success |= info["success"]
        if success:
            ds.save_episode()
            kept += 1
        else:
            ds.clear_episode_buffer()
        print(f"tried {tried}, kept {kept}", flush=True)
    ds.finalize()
    print("dataset", a.root, "episodes", kept, "of", tried)


if __name__ == "__main__":
    main()
