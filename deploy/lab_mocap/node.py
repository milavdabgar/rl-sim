"""Live mocap node: cameras -> AprilTag pose -> 40-byte UDP packets to the quad's Pi (deploy/quad5_runtime/mocap.py).

One thread per camera grabs frames and solves that view (OpenCV releases the GIL, so the views run in parallel);
the main thread fuses the newest view from each camera taken within --skew ms of the newest, and sends a packet. The
cameras are free-running (the UVC Arducams have no shared trigger), so at 120 fps views can be up to 8 ms apart:
1.6 cm of smear at 2 m/s, which is why the fusion window is short.

  venv/bin/python -m deploy.lab_mocap.node --cams lab_cams.json --dev cam0=0 cam1=2 cam2=4 --to 192.168.4.20
"""
import argparse
import json
import socket
import threading
import time

import cv2
import numpy as np

from deploy.quad5_runtime.mocap import pack
from .calibrate import open_cam
from .tracker import Camera, TagMount, Tracker, make_detector

FLAG_VALID, FLAG_SINGLE_VIEW = 1, 2


class CamThread(threading.Thread):
    def __init__(self, cam: Camera, dev, tracker: Tracker, exposure_us):
        super().__init__(daemon=True)
        self.cam, self.tracker, self.det = cam, tracker, make_detector()
        self.cap = open_cam(dev, *cam.size)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)               # V4L2 manual exposure
        self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure_us / 100)    # uvcvideo units of 100 us
        self.latest = None                                        # (t_capture, View or None)
        self.frames = 0

    def run(self):
        while True:
            ok, f = self.cap.read()
            t = time.time()
            if not ok:
                continue
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            self.latest = (t, self.tracker.view(self.cam, g, self.det))
            self.frames += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="lab_cams.json")
    ap.add_argument("--dev", nargs="+", required=True, help="name=V4L2 index/path for each camera")
    ap.add_argument("--to", default="127.0.0.1", help="the quad's Pi")
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--tag-id", type=int, default=0)
    ap.add_argument("--tag-size", type=float, default=0.12)
    ap.add_argument("--exposure-us", type=float, default=1000, help="short, so a moving tag does not blur")
    ap.add_argument("--skew", type=float, default=6.0, help="ms window for fusing views")
    ap.add_argument("--latency-ms", type=float, default=4.0, help="exposure + USB transfer before read() returns")
    a = ap.parse_args()
    cams = {d["name"]: Camera.from_json(d) for d in json.load(open(a.cams))}
    tracker = Tracker(list(cams.values()), TagMount(tag_id=a.tag_id, size_m=a.tag_size))
    threads = []
    for spec in a.dev:
        name, dev = spec.split("=")
        threads.append(CamThread(cams[name], int(dev) if dev.isdigit() else dev, tracker, a.exposure_us))
    for th in threads:
        th.start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame, last_t, sent, t_log = 0, 0.0, 0, time.time()
    nviews_hist = []
    while True:
        lat = [th.latest for th in threads if th.latest is not None]
        newest = max((t for t, _ in lat), default=0.0)
        if newest <= last_t:
            time.sleep(0.0005)
            continue
        last_t = newest
        views = [v for t, v in lat if v is not None and newest - t < a.skew / 1000]
        out = tracker.fuse(views)
        frame += 1
        if out is None:
            sock.sendto(pack(newest, (0, 0, 0), (1, 0, 0, 0), frame, valid=False), (a.to, a.port))
            nviews_hist.append(0)
        else:
            pos, quat, n = out
            pkt = bytearray(pack(newest - a.latency_ms / 1000, pos, quat, frame))
            if n == 1:
                pkt[-4] |= FLAG_SINGLE_VIEW
            sock.sendto(bytes(pkt), (a.to, a.port))
            sent += 1
            nviews_hist.append(n)
        if time.time() - t_log > 2.0:
            dt = time.time() - t_log
            h = np.bincount(nviews_hist, minlength=len(threads) + 1) / max(1, len(nviews_hist))
            fps = " ".join(f"{th.cam.name} {th.frames / dt:.0f}" for th in threads)
            pos_txt = np.round(out[0], 3).tolist() if out else "lost"
            print(f"camera fps: {fps} | sent {sent / dt:.0f} Hz | views 0..n: {np.round(h, 2).tolist()} | "
                  f"pos {pos_txt} | capture-to-send {1000 * (time.time() - newest):.1f} ms")
            for th in threads:
                th.frames = 0
            sent, nviews_hist, t_log = 0, [], time.time()


if __name__ == "__main__":
    main()
