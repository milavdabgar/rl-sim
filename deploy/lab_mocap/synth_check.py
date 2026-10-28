"""Accuracy check of the tracker on rendered images, before any camera is bought or mounted.

Three virtual 1280x800 global-shutter cameras on 2.7 m (9 ft) stands around the 3.6 m net look at the middle of the
flight volume. The quad's tag is rendered into each view with a homography (plus sensor noise and optional motion
blur), then detected and fused exactly as on the real system. Reports detection rate, position / attitude error over
random poses, frame-to-frame jitter at a fixed hover pose, and the velocity noise that jitter turns into in the
runtime's MocapReceiver (the policy was trained with 3 cm/s velocity noise).

  venv/bin/python -m deploy.lab_mocap.synth_check [--tag 0.08] [--hfov 90] [--blur 0]
"""
import argparse

import cv2
import numpy as np

from deploy.quad5_runtime.mocap import MocapReceiver
from .calibrate import FLOOR, FLOOR_SIZE, R_LAB_FLOORTAG, solve_extrinsics
from .tracker import DICT, Camera, TagMount, Tracker, tag_corners

LAYOUTS = {    # camera positions in the lab frame; the net spans |x|, |y| <= 1.8 m
    "bom3": [(-2.2, -2.2, 2.7), (2.2, -2.2, 2.7), (0.0, 2.5, 2.7)],     # 3 stands well outside the net
    "net3": [(-1.9, -1.9, 2.7), (1.9, -1.9, 2.7), (0.0, 2.0, 2.7)],     # 3 stands against the net
    "net4": [(-1.9, -1.9, 2.7), (1.9, -1.9, 2.7), (1.9, 1.9, 2.7), (-1.9, 1.9, 2.7)],
}
STANDS = LAYOUTS["bom3"]
AIM = (0.0, 0.0, 0.8)


def look_at(eye, target):
    """OpenCV camera axes (x right, y down, z forward) as columns, in the lab frame."""
    z = np.subtract(target, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def make_cams(hfov_deg, size=(1280, 800), stands=None):
    f = size[0] / 2 / np.tan(np.radians(hfov_deg) / 2)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    return [Camera(f"cam{i}", K, np.zeros(5), look_at(e, AIM), np.array(e, float), size) for i, e in enumerate(stands or STANDS)]


class Renderer:
    def __init__(self, mount: TagMount, px=400):
        self.mount, self.px, self.side = mount, px, px * 8 // 10   # 36h11 tag: 8 cells incl. border, + white margin
        self.cache = {}

    def tag_img(self, tag_id):
        if tag_id not in self.cache:
            tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), tag_id, self.side)
            img = np.full((self.px, self.px), 255, np.uint8)
            m = (self.px - self.side) // 2
            img[m:m + self.side, m:m + self.side] = tag
            self.cache[tag_id] = img
        return self.cache[tag_id]

    def draw(self, cam: Camera, out, R_lab_tag, t_lab_tag, tag_id, size_m):
        """Warp one tag (with its white margin) into the image, if it faces the camera."""
        R_cam_tag = cam.R_lab_cam.T @ R_lab_tag
        t_cam_tag = cam.R_lab_cam.T @ (t_lab_tag - cam.t_lab_cam)
        if t_cam_tag[2] < 0.2 or R_cam_tag[2, 2] > -0.05:    # behind the camera, or tag facing away
            return False
        obj = tag_corners(size_m * self.px / self.side)
        img_pts, _ = cv2.projectPoints(obj, cv2.Rodrigues(R_cam_tag)[0], t_cam_tag, cam.K, cam.dist)
        src = np.float32([[0, 0], [self.px, 0], [self.px, self.px], [0, self.px]])
        H = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
        w, h = cam.size
        warped = cv2.warpPerspective(self.tag_img(tag_id), H, (w, h), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full((self.px, self.px), 255, np.uint8), H, (w, h), flags=cv2.INTER_AREA)
        a = mask.astype(np.float32) / 255
        out[:] = (a * warped + (1 - a) * out).astype(np.float32)
        return True

    def finish(self, out, rng, blur_px=0.0, noise=3.0):
        if blur_px > 0:
            kk = np.zeros((int(2 * blur_px) + 1,) * 2, np.float32)
            kk[kk.shape[0] // 2, :] = 1.0 / kk.shape[1]
            out = cv2.filter2D(out, -1, kk)
        return np.clip(out + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)

    def render(self, cam: Camera, pos, R_lab_body, rng, blur_px=0.0, bg=70):
        mt = self.mount
        out = np.full(cam.size[::-1], bg, np.float32)
        if not self.draw(cam, out, R_lab_body @ mt.R_body_tag, pos + R_lab_body @ mt.t_body_tag, mt.tag_id, mt.size_m):
            return None
        return self.finish(out, rng, blur_px)

    def render_floor(self, cam: Camera, rng, bg=110):
        out = np.full(cam.size[::-1], bg, np.float32)
        for i, (x, y) in FLOOR.items():
            self.draw(cam, out, R_LAB_FLOORTAG, np.array([x, y, 0.0]), i, FLOOR_SIZE)
        return self.finish(out, rng)


def rand_rot(rng, max_tilt_deg):
    yaw = rng.uniform(-np.pi, np.pi)
    tilt = np.radians(rng.uniform(0, max_tilt_deg))
    ax = rng.uniform(0, 2 * np.pi)
    Rz = cv2.Rodrigues(np.array([0, 0, yaw]))[0]
    Rt = cv2.Rodrigues(tilt * np.array([np.cos(ax), np.sin(ax), 0]))[0]
    return Rz @ Rt


def ang_err_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=float, default=0.08, help="tag edge (black border) in m")
    ap.add_argument("--hfov", type=float, default=90.0)
    ap.add_argument("--blur", type=float, default=0.0, help="horizontal motion blur, px")
    ap.add_argument("--poses", type=int, default=300)
    ap.add_argument("--layout", default="bom3", choices=list(LAYOUTS))
    ap.add_argument("--box", type=float, default=1.5, help="half-width of the sampled flight area, m")
    ap.add_argument("--zmin", type=float, default=0.3)
    ap.add_argument("--zmax", type=float, default=1.8)
    ap.add_argument("--calib", action="store_true",
                    help="track with extrinsics solved from rendered floor tags instead of the true ones")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    mount = TagMount(size_m=a.tag)
    cams = make_cams(a.hfov, stands=LAYOUTS[a.layout])
    ren = Renderer(mount)
    track_cams = cams
    if a.calib:
        track_cams = []
        for c in cams:
            sol = solve_extrinsics(ren.render_floor(c, rng), c.K, c.dist)
            if sol is None:
                raise SystemExit(f"{c.name}: fewer than 2 floor tags visible")
            R, t, ids, rms = sol
            print(f"  {c.name} extrinsics from floor tags {ids}: centre error {1000 * np.linalg.norm(t - c.t_lab_cam):.1f} mm,"
                  f" rotation error {np.degrees(np.arccos(np.clip((np.trace(R.T @ c.R_lab_cam) - 1) / 2, -1, 1))):.3f} deg,"
                  f" rms {rms:.2f} px")
            track_cams.append(Camera(c.name, c.K, c.dist, R, t, c.size))

    pos_err, ang_err, nviews, missed = [], [], [], 0
    for _ in range(a.poses):
        pos = np.array([rng.uniform(-a.box, a.box), rng.uniform(-a.box, a.box), rng.uniform(a.zmin, a.zmax)])
        R = rand_rot(rng, 30)
        tr = Tracker(track_cams, mount)
        views = []
        for c, tc in zip(cams, track_cams):
            img = ren.render(c, pos, R, rng, a.blur)
            views.append(None if img is None else tr.view(tc, img))
        out = tr.fuse(views)
        if out is None:
            missed += 1
            continue
        p, q, n = out
        pos_err.append(np.linalg.norm(p - pos))
        ang_err.append(ang_err_deg(quat_to_R(q), R))
        nviews.append(n)
    pe, ae = 100 * np.array(pos_err), np.array(ang_err)
    print(f"layout {a.layout}, tag {100 * a.tag:.0f} cm, HFOV {a.hfov:.0f} deg, blur {a.blur} px, {a.poses} random poses "
          f"(|x|,|y| <= {a.box} m, z {a.zmin}-{a.zmax} m, tilt <= 30 deg)")
    print(f"  tracked {100 * (1 - missed / a.poses):.1f}%  views per pose {np.mean(nviews):.2f}  "
          f"position error median {np.median(pe):.2f} cm, p95 {np.percentile(pe, 95):.2f} cm, max {pe.max():.2f}")
    print(f"  attitude error median {np.median(ae):.2f} deg, p95 {np.percentile(ae, 95):.2f}, max {ae.max():.1f}")
    nv = np.array(nviews)
    for n in sorted(set(nv)):
        m = nv == n
        print(f"    seen by {n} camera(s): {100 * m.mean():4.1f}% of tracked poses, position median "
              f"{np.median(pe[m]):.2f} cm / p95 {np.percentile(pe[m], 95):.2f} cm, attitude median {np.median(ae[m]):.2f} deg")

    # jitter at a hover pose: independent noise each frame, tracker state carried (as in flight)
    tr = Tracker(track_cams, mount)
    pos, R = np.array([0.3, -0.2, 1.0]), rand_rot(rng, 5)
    est = []
    for k in range(240):
        out = tr.fuse([tr.view(tc, img) for c, tc in zip(cams, track_cams)
                       if (img := ren.render(c, pos, R, rng, a.blur)) is not None])
        if out is not None:
            est.append(out[0])
    est = np.array(est)
    rx = MocapReceiver.__new__(MocapReceiver)                 # just the filter, no socket
    rx.alpha, rx.pos, rx.quat, rx.vel, rx.t, rx.t_rx = 0.5, None, None, np.zeros(3), None, None
    vel = []
    for k, p in enumerate(est):
        rx.update(k / 120.0, p, np.array([1.0, 0, 0, 0]))
        vel.append(rx.vel.copy())
    vel = np.array(vel[20:])
    print(f"  hover jitter (240 frames at 120 Hz): std xyz {np.round(1000 * est.std(0), 2).tolist()} mm; "
          f"MocapReceiver velocity noise std {np.round(100 * vel.std(0), 1).tolist()} cm/s (trained: 3)")


if __name__ == "__main__":
    main()
