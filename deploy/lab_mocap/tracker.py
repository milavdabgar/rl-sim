"""AprilTag pose tracking with fixed, calibrated cameras: the lab's mocap for the 5" quad.

Each camera sees the tag on top of the quad, solves its pose (IPPE for a square planar target), and moves it into the
lab frame through that camera's extrinsics. The views are then fused by refining one pose against the tag corners
seen by every camera (least squares on reprojection error), which triangulates depth over the camera baseline;
monocular tag depth is off by ~8 cm per pixel of corner error at 3.5 m. The lab frame is x forward, y left, z up with its
origin on the floor tag (see calibrate.py), the same frame the runtime and the policy use.

A planar tag has a two-fold pose ambiguity (the tag looks the same tilted toward or away from the camera), which
shows up as attitude flips of 10-40 deg at small tag sizes. The quad never tilts past 60 deg in flight (safety.py
faults there), so of IPPE's two solutions we keep the one whose tag normal points up in the lab frame and is
closest to the previous attitude.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

DICT = cv2.aruco.DICT_APRILTAG_36h11


@dataclass
class Camera:
    name: str
    K: np.ndarray                       # 3x3 intrinsics
    dist: np.ndarray                    # distortion (k1 k2 p1 p2 k3)
    R_lab_cam: np.ndarray               # camera -> lab rotation
    t_lab_cam: np.ndarray               # camera centre in the lab frame, m
    size: tuple = (1280, 800)

    def to_json(self):
        return {"name": self.name, "K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
                "R_lab_cam": self.R_lab_cam.tolist(), "t_lab_cam": self.t_lab_cam.tolist(), "size": list(self.size)}

    @classmethod
    def from_json(cls, d):
        return cls(d["name"], np.array(d["K"]), np.array(d["dist"]), np.array(d["R_lab_cam"]),
                   np.array(d["t_lab_cam"]), tuple(d["size"]))


@dataclass
class TagMount:
    """Where the tag sits on the quad: tag frame (OpenCV IPPE_SQUARE: x right and y up on the printed tag, z out of
    its face) to body FLU. Default: tag face up on the top plate, its top edge toward the nose, centre 3 cm above
    the CoM. Columns of R_body_tag are the tag axes in the body frame."""
    tag_id: int = 0
    size_m: float = 0.08
    R_body_tag: np.ndarray = field(default_factory=lambda: np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    t_body_tag: np.ndarray = field(default_factory=lambda: np.array([0.0, 0, 0.03]))


def tag_corners(size):
    """Tag corners in the tag frame, in the detector's order (TL, TR, BR, BL), as IPPE_SQUARE requires."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)


def rot_to_quat(R):
    """Rotation matrix -> quaternion wxyz (w >= 0)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


@dataclass
class View:
    cam: str
    pos: np.ndarray                     # body origin in the lab frame
    R: np.ndarray                       # body -> lab
    depth: float
    reproj_px: float
    px_size: float                      # tag edge length in pixels
    corners: np.ndarray = None          # detected tag corners, px
    alts: list = field(default_factory=list)   # every IPPE solution that passed the up check, as (pos, R)


class Tracker:
    def __init__(self, cams, mount: TagMount | None = None, max_reproj_px=2.0):
        self.cams = {c.name: c for c in cams}
        self.mount = mount or TagMount()
        self.det = make_detector()
        self.max_reproj = max_reproj_px
        self.prev_R = None

    def view(self, cam: Camera, gray, detector=None):
        """Pose of the quad from one camera image, or None. Pass a per-thread detector when calling from threads."""
        corners, ids, _ = (detector or self.det).detectMarkers(gray)
        if ids is None:
            return None
        hit = np.flatnonzero(ids.ravel() == self.mount.tag_id)
        if len(hit) == 0:
            return None
        img = corners[hit[0]].reshape(4, 2).astype(np.float64)
        obj = tag_corners(self.mount.size_m)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        cands = []
        for rv, tv, err in zip(rvecs, tvecs, np.ravel(errs)):
            R_cam_tag = cv2.Rodrigues(rv)[0]
            R_lab_body = cam.R_lab_cam @ R_cam_tag @ self.mount.R_body_tag.T
            if R_lab_body[2, 2] < np.cos(np.radians(75)) or err > self.max_reproj:   # body z must point up
                continue
            pos = cam.R_lab_cam @ tv.ravel() + cam.t_lab_cam - R_lab_body @ self.mount.t_body_tag
            # prefer the solution nearest the previous attitude; on the first frame, the lower reprojection error
            score = err if self.prev_R is None else ang(self.prev_R, R_lab_body)
            cands.append((score, pos, R_lab_body, float(tv.ravel()[2]), float(err)))
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        _, pos, R_lab_body, depth, err = cands[0]
        px = float(np.mean(np.linalg.norm(img - np.roll(img, 1, 0), axis=1)))
        return View(cam.name, pos, R_lab_body, depth, err, px, img, [(c[1], c[2]) for c in cands])

    def _residual(self, x, views, R0):
        R = cv2.Rodrigues(x[3:])[0] @ R0
        mt = self.mount
        pts_body = (mt.R_body_tag @ tag_corners(mt.size_m).T).T + mt.t_body_tag
        res = []
        for v in views:
            cam = self.cams[v.cam]
            pts_lab = (R @ pts_body.T).T + x[:3]
            pts_cam = (cam.R_lab_cam.T @ (pts_lab - cam.t_lab_cam).T).T
            proj, _ = cv2.projectPoints(pts_cam, np.zeros(3), np.zeros(3), cam.K, cam.dist)
            res.append((proj.reshape(4, 2) - v.corners).ravel())
        return np.concatenate(res)

    def refine(self, views, pos, R):
        """Pose that best reprojects the tag corners into every view at once. With two or more cameras this
        triangulates the depth over the camera baseline instead of taking it from the tag's apparent size."""
        sol = least_squares(self._residual, np.concatenate([pos, np.zeros(3)]), args=(views, R), method="lm")
        return sol.x[:3], cv2.Rodrigues(sol.x[3:])[0] @ R, float(np.sqrt(np.mean(sol.fun ** 2)))

    def fuse(self, views):
        """Joint multi-view refinement, started from each view's surviving IPPE solutions (only the one nearest the
        previous attitude once tracking); returns (pos, quat wxyz, number of views) or None."""
        views = [v for v in views if v is not None]
        if not views:
            return None
        inits = [(v.pos, v.R) for v in views] if self.prev_R is not None else [a for v in views for a in v.alts]
        best = None
        for p0, R0 in inits:
            pos, R, rms = self.refine(views, p0, R0)
            if R[2, 2] < np.cos(np.radians(75)):
                continue
            if best is None or rms < best[2] - 1e-3:
                best = (pos, R, rms)
            if self.prev_R is not None:
                break
        if best is None or best[2] > self.max_reproj:
            return None
        self.prev_R = best[1]
        return best[0], rot_to_quat(best[1]), len(views)


def ang(Ra, Rb):
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
