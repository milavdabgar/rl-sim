"""Visual domain randomization for the SO-101 pick-and-place cameras (sim-to-real for the ACT policy).

Render-only: lighting, camera pose / field of view, colours of the table, floor, bin, arm and distractor cubes, and
per-frame brightness / contrast / noise. Physics is untouched, so the scripted demos and success checks are the same.
The target cube stays red (the task says "the red cube") but its shade varies; distractors are kept away from red.

One draw per episode (`episode(seed)`), so a rollout with the same seed sees the same scene. Used by
rlsim.so101_record_sim_dataset --visual-dr and rlsim.so101_act_rollout --visual-dr.
"""
import os

import mujoco
import numpy as np

TARGET_GEOM = 2                 # red cube
DISTRACTOR_GEOMS = (3, 4, 5)    # blue, green, yellow cubes
BIN_GEOMS = (6, 7, 8, 9, 10)
FLOOR_TABLE_MATS = (0, 1)       # groundplane, wood_table_mat
ARM_MATS = tuple(range(2, 15))
MOTOR_MATS = (4, 11)            # sts3215 servos: stay dark, only tinted
ARM_RECOLOUR_P = 0.6            # chance the printed parts get a random filament colour (students print what they have)

# ranges (2026-11-13 first version; widen after the first sweep if the policy copes)
LIGHT_SCALE = (0.4, 1.6)        # main light diffuse
LIGHT_TINT = 0.12               # per-channel +-
LIGHT_POS = 0.6                 # m, +- per axis
HEAD_AMBIENT = (0.1, 0.5)
HEAD_DIFFUSE = (0.3, 0.9)
CAM_POS = 0.02                  # m, +- per axis in the mount body frame
CAM_ROT_DEG = 4.0               # random axis
CAM_FOVY_DEG = 4.0
IMG_GAIN = (0.8, 1.2)
IMG_BIAS = 15.0                 # +- grey levels
IMG_NOISE = 3.0                 # std, grey levels, per frame
# 2026-11-14: SO101_VDR_SCALE (default 1) widens every range above about its centre, e.g. 1.5 for the "wide" sweep
SCALE = float(os.environ.get("SO101_VDR_SCALE", "1"))


def _w(lo, hi, s=SCALE):
    c, h = (lo + hi) / 2, (hi - lo) / 2 * s
    return c - h, c + h


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class VisualDR:
    def __init__(self, model, cam_names):
        self.m = model
        self.cams = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in cam_names]
        self.nom = {k: getattr(model, k).copy() for k in
                    ("light_pos", "light_diffuse", "light_ambient", "cam_pos", "cam_quat", "cam_fovy", "mat_rgba",
                     "geom_rgba")}
        self.nom_head = (model.vis.headlight.ambient.copy(), model.vis.headlight.diffuse.copy())
        self.rng = np.random.default_rng(0)
        self.gain, self.bias = 1.0, np.zeros(3)

    def restore(self):
        for k, v in self.nom.items():
            getattr(self.m, k)[:] = v
        self.m.vis.headlight.ambient[:], self.m.vis.headlight.diffuse[:] = self.nom_head
        self.gain, self.bias = 1.0, np.zeros(3)

    def episode(self, seed):
        self.restore()
        r = self.rng = np.random.default_rng(seed + 7_919)
        m, u = self.m, r.uniform
        # lighting
        tint = 1 + u(-LIGHT_TINT * SCALE, LIGHT_TINT * SCALE, 3)
        m.light_diffuse[:] = np.clip(self.nom["light_diffuse"] * u(*np.clip(_w(*LIGHT_SCALE), 0.25, None)) * tint, 0, 1)
        m.light_pos[:] = self.nom["light_pos"] + u(-LIGHT_POS * SCALE, LIGHT_POS * SCALE, self.nom["light_pos"].shape)
        m.vis.headlight.ambient[:] = u(*np.clip(_w(*HEAD_AMBIENT), 0.02, 1))
        m.vis.headlight.diffuse[:] = u(*np.clip(_w(*HEAD_DIFFUSE), 0.05, 1))
        # cameras
        for c in self.cams:
            m.cam_pos[c] = self.nom["cam_pos"][c] + u(-CAM_POS * SCALE, CAM_POS * SCALE, 3)
            axis = r.normal(size=3)
            axis /= np.linalg.norm(axis)
            ang = np.radians(u(-CAM_ROT_DEG * SCALE, CAM_ROT_DEG * SCALE))
            dq = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])
            q = _quat_mul(self.nom["cam_quat"][c], dq)
            m.cam_quat[c] = q / np.linalg.norm(q)
            m.cam_fovy[c] = self.nom["cam_fovy"][c] + u(-CAM_FOVY_DEG * SCALE, CAM_FOVY_DEG * SCALE)
        # colours
        for i in FLOOR_TABLE_MATS:
            m.mat_rgba[i, :3] = np.clip(self.nom["mat_rgba"][i, :3] * u(0.5, 1.5) * (1 + u(-0.25, 0.25, 3)), 0, 1)
        filament = u(0.05, 1.0, 3) if u() < ARM_RECOLOUR_P else None
        for i in ARM_MATS:
            base = self.nom["mat_rgba"][i, :3] if filament is None or i in MOTOR_MATS else filament
            m.mat_rgba[i, :3] = np.clip(base * u(0.9, 1.1) * (1 + u(-0.05, 0.05, 3)), 0, 1)
        bin_rgb = np.clip(self.nom["geom_rgba"][BIN_GEOMS[0], :3] * u(0.5, 2.5) + u(-0.08, 0.08, 3), 0, 1)
        for g in BIN_GEOMS:
            m.geom_rgba[g, :3] = bin_rgb
        m.geom_rgba[TARGET_GEOM, :3] = [u(0.65, 1.0), u(0.05, 0.3), u(0.05, 0.3)]
        for g in DISTRACTOR_GEOMS:
            rgb = self.nom["geom_rgba"][g, :3] + u(-0.15, 0.15, 3)
            rgb[0] = min(rgb[0], max(rgb[1], rgb[2]))          # never redder than it is green/blue
            m.geom_rgba[g, :3] = np.clip(rgb, 0, 1)
        # image
        self.gain, self.bias = u(*_w(*IMG_GAIN)), u(-IMG_BIAS * SCALE, IMG_BIAS * SCALE) + u(-4, 4, 3)

    def image(self, img):
        out = img.astype(np.float32) * self.gain + self.bias + self.rng.normal(0, IMG_NOISE * SCALE, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
