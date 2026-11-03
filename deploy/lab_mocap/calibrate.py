"""Camera calibration for the lab mocap: intrinsics from a ChArUco board, extrinsics from tags on the floor.

Intrinsics, once per camera (lens focus fixed with glue/tape afterwards). Wave the printed board through the whole
image at different tilts; 'c' captures a frame, 'q' finishes:
  venv/bin/python -m deploy.lab_mocap.calibrate intrinsics --cam 0 --name cam0 --out lab_cams.json

Extrinsics, every time a stand is moved. Lay the five floor tags (FLOOR below; print each with a 20 cm black square,
top edge toward lab +x, i.e. toward the side the pilot faces) flat at their marks, then:
  venv/bin/python -m deploy.lab_mocap.calibrate extrinsics --cam 0 --name cam0 --out lab_cams.json

The floor tags span 2 m, so the extrinsic solve uses 20 points spread over the volume rather than one tag's 4
corners; synth_check.py --calib checks this end to end on rendered images.
"""
import argparse
import json
import os

import cv2
import numpy as np

from .tracker import DICT, Camera, make_detector, tag_corners

# floor tags: id -> centre in the lab frame (m); all lie flat, face up, top edge toward +x
FLOOR = {100: (0.0, 0.0), 101: (1.0, 1.0), 102: (1.0, -1.0), 103: (-1.0, -1.0), 104: (-1.0, 1.0)}
FLOOR_SIZE = 0.20
# tag frame (x right, y up on the print, z out of the face) -> lab, for a tag lying face up with its top toward +x
R_LAB_FLOORTAG = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
BOARD = dict(squares=(7, 5), square_m=0.04, marker_m=0.03)        # A4 print; measure and correct square_m


def floor_points(ids):
    """Lab-frame corners of the detected floor tags, in detector order."""
    return np.array([R_LAB_FLOORTAG @ c + np.array([*FLOOR[i], 0.0]) for i in ids for c in tag_corners(FLOOR_SIZE)])


def solve_extrinsics(gray, K, dist, detector=None):
    """Camera pose from the floor tags in one image -> (R_lab_cam, t_lab_cam, ids used, rms px) or None."""
    detector = detector or make_detector()
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    keep = [(i, c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners) if int(i) in FLOOR]
    if len(keep) < 2:
        return None
    obj = floor_points([int(i) for i, _ in keep])
    img = np.concatenate([c for _, c in keep]).astype(np.float64)
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    rms = float(np.sqrt(np.mean((proj.reshape(-1, 2) - img) ** 2)))
    R_cam_lab = cv2.Rodrigues(rv)[0]
    return R_cam_lab.T, -R_cam_lab.T @ tv.ravel(), sorted(int(i) for i, _ in keep), rms


def board():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)    # a different family from the flight tags
    return cv2.aruco.CharucoBoard(BOARD["squares"], BOARD["square_m"], BOARD["marker_m"], d)


def solve_intrinsics(frames):
    det = cv2.aruco.CharucoDetector(board())
    obj_all, img_all = [], []
    for g in frames:
        ch_corners, ch_ids, _, _ = det.detectBoard(g)
        if ch_ids is not None and len(ch_ids) >= 8:
            o, i = board().matchImagePoints(ch_corners, ch_ids)
            obj_all.append(o)
            img_all.append(i)
    h, w = frames[0].shape[:2]
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_all, img_all, (w, h), None, None)
    return K, dist.ravel()[:5], rms, len(obj_all)


def open_cam(index, w=1280, h=800, fps=120):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def load(path):
    return {d["name"]: d for d in json.load(open(path))} if os.path.exists(path) else {}


def save(path, cams):
    json.dump(list(cams.values()), open(path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["intrinsics", "extrinsics", "board"])
    ap.add_argument("--cam", default="0", help="V4L2 index or device path")
    ap.add_argument("--name", default="cam0")
    ap.add_argument("--out", default="lab_cams.json")
    a = ap.parse_args()
    if a.step == "board":
        img = board().generateImage((2480, 1754), marginSize=60)     # A4 at 300 dpi
        cv2.imwrite("charuco_A4.png", img)
        for i in FLOOR:
            tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), i, 2362)   # 20 cm at 300 dpi
            cv2.imwrite(f"floor_tag_{i}.png", cv2.copyMakeBorder(tag, 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=255))
        quad = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), 0, 1417)     # 12 cm at 300 dpi
        cv2.imwrite("quad_tag_0.png", cv2.copyMakeBorder(quad, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=255))
        print("wrote charuco_A4.png, floor_tag_*.png and quad_tag_0.png (node.py defaults: id 0, 12 cm); "
              "print at 100% scale, then measure the black square")
        return
    cams = load(a.out)
    cap = open_cam(int(a.cam) if a.cam.isdigit() else a.cam)
    if a.step == "intrinsics":
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            cv2.imshow("intrinsics: c = capture, q = solve", g)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("c"):
                frames.append(g)
                print(f"{len(frames)} frames")
            elif k == ord("q") and len(frames) >= 10:
                break
        K, dist, rms, n = solve_intrinsics(frames)
        print(f"{n} usable frames, reprojection rms {rms:.3f} px (aim for < 0.5)\nK = {K.round(1).tolist()}")
        h, w = frames[0].shape[:2]
        prev = cams.get(a.name, {})
        cams[a.name] = Camera(a.name, K, dist, np.array(prev.get("R_lab_cam", np.eye(3))),
                              np.array(prev.get("t_lab_cam", np.zeros(3))), (w, h)).to_json()
    else:
        c = Camera.from_json(cams[a.name])
        sols = []
        for _ in range(60):                                          # average 60 frames of the static scene
            ok, f = cap.read()
            if ok:
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
                s = solve_extrinsics(g, c.K, c.dist)
                if s:
                    sols.append(s)
        if not sols:
            raise SystemExit("no floor tags found (need at least 2 of " + str(list(FLOOR)) + ")")
        t = np.median([s[1] for s in sols], 0)
        R = min(sols, key=lambda s: np.linalg.norm(s[1] - t))[0]
        print(f"{a.name}: centre {t.round(3).tolist()} m, tags {sols[0][2]}, rms {np.median([s[3] for s in sols]):.2f} px")
        c.R_lab_cam, c.t_lab_cam = R, t
        cams[a.name] = c.to_json()
    save(a.out, cams)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
