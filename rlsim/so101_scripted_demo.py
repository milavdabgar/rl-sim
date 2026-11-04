"""Scripted pick-and-place demonstrator for the SO-101 sim (SO101PickPlace-v0), standing in for a student on the
leader arm: it records the demos that the LeRobot pipeline rehearsal (planning/GPU_PLAN_2026-11.md, S1) trains ACT on.

Waypoints for the gripper tip (site gripperframe): above the block, down, close, lift, above the bin, down, open.
Joint targets come from damped-least-squares IK on the tip position plus the fingers pointing straight down (the site's
x axis is the finger direction), and are sent as position-servo targets, as LeRobot sends them to the real STS3215s.

  venv/bin/python -m rlsim.so101_scripted_demo --episodes 20            # success rate only
  venv/bin/python -m rlsim.so101_scripted_demo --episodes 3 --video out.mp4
"""
import argparse

import gymnasium as gym
import mujoco
import numpy as np

import rlsim.so101_pickplace_env  # noqa: F401  (registers SO101PickPlace-v0)

ARM = slice(28, 33)                 # pan, lift, elbow, wrist flex, wrist roll (qpos addresses)
GRIP_OPEN, GRIP_CLOSED = 1.0, -0.1  # gripper joint targets, rad
HOVER = 0.08                        # tip height above the block centre while hovering, m
GRASP_DEPTH = 0.02                  # the jaws grip ~2 cm behind the tip: grasp with the tip this far past the centre
JAW_OFFSET = 0.02                   # block centre to the fixed jaw, along the jaw-closing axis (site z)
TABLE_Z = 0.805                     # lowest tip height (table top 0.800)
DOWN = np.array([0.0, 0.0, -1.0])


class Demonstrator:
    def __init__(self, env, speed=0.25, rng=None):
        self.u = env.unwrapped
        self.m, self.d = self.u.model, self.u.data
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.ik = mujoco.MjData(self.m)
        self.dofs = self.m.jnt_dofadr[4:9]                  # the 5 arm joints (after the 4 free blocks)
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.down, self.err = DOWN, 0.0
        self.speed, self.rng = speed, rng or np.random.default_rng(0)

    def approach(self, p, pitch):
        """Finger direction: towards p from the base, tilted pitch rad below horizontal."""
        r = p[:2] - self.d.xpos[self.base][:2]
        r = r / (np.linalg.norm(r) + 1e-9)
        return np.array([r[0] * np.cos(pitch), r[1] * np.cos(pitch), -np.sin(pitch)])

    def steepest(self, points):
        """The steepest finger pitch (90 deg = straight down) at which IK reaches every point within 6 mm (the tip sits a little off the pan plane)."""
        for deg in range(90, 0, -5):
            ok = True
            for p in points:
                self.down = self.approach(p, np.radians(deg))
                q = self.solve(p, self.d.qpos[ARM].copy(), iters=300)
                ok &= self.err < 0.006
            if ok:
                return np.radians(deg)
        return 0.0

    def solve(self, target, q0, iters=60):
        """Joint targets (5) putting the tip at target with the fingers along self.down, starting from q0."""
        ik, m = self.ik, self.m
        ik.qpos[:] = self.d.qpos
        ik.qpos[ARM] = q0
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, ik)
            mujoco.mj_comPos(m, ik)
            p, R = ik.site_xpos[self.site], ik.site_xmat[self.site].reshape(3, 3)
            side = np.cross(self.down, [0.0, 0.0, 1.0])         # jaws close horizontally: the site's z axis
            side /= np.linalg.norm(side) + 1e-9
            e = np.concatenate([target - p, 0.3 * (np.cross(R[:, 0], self.down) + np.cross(R[:, 2], side))])
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(m, ik, jp, jr, self.site)
            J = np.vstack([jp, 0.3 * jr])[:, self.dofs]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            ik.qpos[ARM] = np.clip(ik.qpos[ARM] + dq, m.jnt_range[4:9, 0], m.jnt_range[4:9, 1])
        mujoco.mj_kinematics(m, ik)
        self.err = np.linalg.norm(target - ik.site_xpos[self.site])
        return ik.qpos[ARM].copy()

    def plan(self):
        """Waypoints (tip position, gripper target, seconds) for this episode's block."""
        b = self.d.xpos[self.u._block_body_id].copy()
        t = self.u._bin_target()
        tip = self.d.site_xpos[self.site].copy()
        up = lambda p, h: p + np.array([0, 0, h])
        def grasp(pitch):           # the fixed jaw (the tip site) beside the block, the moving jaw opens over it
            a = self.approach(b, pitch)
            side = np.cross(a, [0.0, 0.0, 1.0])
            side /= np.linalg.norm(side)
            return np.maximum(b + GRASP_DEPTH * a - JAW_OFFSET * side, [-9, -9, TABLE_Z])
        pb = self.steepest([up(b, HOVER), grasp(np.radians(60))])
        gb = grasp(pb)
        pt = self.steepest([up(t, HOVER + 0.04), up(t, 0.05)])
        self.pitches = (pb, pt)
        return [(up(b, HOVER), GRIP_OPEN, None, pb), (gb, GRIP_OPEN, None, pb),
                (gb, GRIP_CLOSED, 0.5, pb), (up(b, HOVER + 0.04), GRIP_CLOSED, None, pb),
                (up(t, HOVER + 0.04), GRIP_CLOSED, None, pt), (up(t, 0.05), GRIP_CLOSED, None, pt),
                (up(t, 0.05), GRIP_OPEN, 0.4, pt), (up(t, HOVER + 0.04), GRIP_OPEN, None, pt)], tip

    def actions(self):
        """Yields 6-joint position targets at the env's control rate (100 Hz) until the plan is done."""
        dt = self.m.opt.timestep * self.u.frame_skip
        wps, tip = self.plan()
        q0 = self.d.qpos[ARM].copy()
        p, pitch = wps[0][0], wps[0][3]                 # first move in joint space: straight-line tip paths from the
        self.down = self.approach(p, pitch)             # folded start pose sweep the fingers through the table
        q1 = self.solve(p, q0, iters=500)
        n = int(1.2 / dt)
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            yield np.append(q0 + (q1 - q0) * s, GRIP_OPEN * min(1.0, 2 * k / n))
        q, g, tip = q1, GRIP_OPEN, p
        for p, g_new, hold, pitch_new in wps:
            n = max(1, int((hold or np.linalg.norm(p - tip) / self.speed) / dt))
            pitch = pitch_new if pitch is None else pitch
            for k in range(1, n + 1):
                x = tip + (p - tip) * k / n
                self.down = self.approach(x, pitch + (pitch_new - pitch) * k / n)
                q = self.solve(x, q)
                g = g + (g_new - g) * min(1.0, 3 * k / n)
                yield np.append(q, g)
            tip, pitch = p, pitch_new
        for _ in range(int(0.5 / dt)):
            yield np.append(q, g)


def run(episodes, seed=0, video=None, speed=0.25):
    env = gym.make("SO101PickPlace-v0", render_mode="rgb_array" if video else None, max_episode_steps=2000,
                   width=480, height=360, camera_name="sideview") if video else \
        gym.make("SO101PickPlace-v0", max_episode_steps=2000)
    frames, ok = [], 0
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        demo, success = Demonstrator(env, speed), False
        for i, a in enumerate(demo.actions()):
            _, _, term, trunc, info = env.step(a)
            success |= info["success"]
            if video and i % 3 == 0:
                frames.append(env.render())
            if term or trunc:
                break
        ok += success
        print(f"episode {ep}: {'success' if success else 'fail'}  grasped={env.unwrapped._ever_grasped}", flush=True)
    print(f"success {ok}/{episodes}")
    if video:
        import imageio
        imageio.mimsave(video, frames, fps=33)
    return ok / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.25, help="tip speed between waypoints, m/s")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    run(a.episodes, a.seed, a.video, a.speed)


if __name__ == "__main__":
    main()
