# lab_mocap: fixed-camera AprilTag tracking for the 5" quad

```
3-4 x Arducam 120 fps global-shutter (1280x800) ── one thread per camera: AprilTag 36h11 detect + IPPE pose
                                                     └─> joint multi-view refinement ─> 40-byte UDP pose ─> quad's Pi
```

| File | What it does |
|---|---|
| `tracker.py` | Tag detection, IPPE pose per view, planar-flip rejection (body z must point up; nearest the previous attitude), and joint least-squares refinement over every view (triangulates depth). |
| `calibrate.py` | Prints the ChArUco board and floor tags (`board`); intrinsics per camera from the board; extrinsics from 5 floor tags spread over 2 m. Writes `lab_cams.json`. |
| `node.py` | Live loop: camera threads, fusion of views within 6 ms of each other, `mocap.pack()` packets to the Pi (flag bit 1 = valid, bit 2 = only one camera saw the tag). Prints camera fps, views per frame, capture-to-send latency. |
| `synth_check.py` | Renders the tag (and the floor tags, with `--calib`) into virtual cameras and reports accuracy. Use it to choose the tag size, lenses and stand layout before buying or mounting. |

## Rendered-image results (2026-10-28)

Flight area |x|, |y| <= 1 m, z 0.6-1.6 m, tilt up to 30 deg, 300 random poses; extrinsics solved from the rendered floor tags (`--calib`):

| Setup | Tracked | Position error median / p95 / max | Attitude median / max | Poses seen by only 1 camera |
|---|---|---|---|---|
| 3 cameras against the net, 70 deg lens, 12 cm tag | 100% | 0.26 / 0.96 / 2.9 cm | 0.8 / 2.4 deg | 8% (1-2 cm error there) |
| 4 cameras at the net corners, 70 deg lens, 12 cm tag | 100% | 0.12 / 0.21 / 0.25 cm | 0.8 / 2.8 deg | 0% |

What decided the design:
- **Joint refinement, not averaging.** A single tag's depth is off by about 8 cm per pixel of corner error at 3.5 m. Averaging per-camera poses left a 2-3 cm median error; refining one pose against all views brought it to 1-3 mm.
- **8 cm tag is too small** at these distances (15 px, 85% tracked). Use 12 cm or more, on a light foam plate on top of the quad.
- **70 deg lenses beat 90 deg** (2.2-2.5 vs 1.6 views per pose), and stands close to the net beat stands 2.2 m out: a tag tilted away is too oblique to detect from far away.
- **A fourth camera removes single-view poses entirely.** The BOM has three; adding one more (Rs 6,963 + Rs 634 stand) takes the worst case from 2.9 cm to 2.5 mm.
- **Velocity noise** in the runtime's MocapReceiver comes out well under the 3 cm/s the policy was trained with. Rendered images are optimistic: expect more jitter from lighting, vibration and blur, and re-measure on the real rig.

Detection is 1.4 ms per 1280x800 view and fusion 1 ms (this PC), so 120 Hz with 4 cameras fits on a laptop.

## Setting up

```bash
venv/bin/python -m deploy.lab_mocap.calibrate board                         # print at 100%, measure, fix BOARD/FLOOR_SIZE
venv/bin/python -m deploy.lab_mocap.calibrate intrinsics --cam 0 --name cam0  # per camera; rms < 0.5 px
venv/bin/python -m deploy.lab_mocap.calibrate extrinsics --cam 0 --name cam0  # per camera, floor tags in place
venv/bin/python -m deploy.lab_mocap.node --dev cam0=0 cam1=2 cam2=4 --to <Pi IP>
venv/bin/python -m deploy.lab_mocap.synth_check --layout net4 --tag 0.12 --hfov 70 --box 1.0 --zmin 0.6 --zmax 1.6 --calib
```

Before the first flight: hold the quad still at a few taped floor marks and check the node's position against the tape, move it by hand and check that velocity and yaw look right in the runtime's log, and measure capture-to-send latency (the policy is trained for 10-50 ms in total).
