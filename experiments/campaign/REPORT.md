# Isaac Lab campaign — status

_Regenerated 2026-09-09 00:33 IST. 16 of 79 experiments complete._

**6 experiment(s) exited non-zero — see the failures table below.**

## Block A — the Phase 0 gate: what does a depth camera cost?

| envs | no camera | depth camera | camera cost |
|---:|---:|---:|---:|

**All A-cam (depth camera) runs crashed — see Failures below. This is a renderer/driver bug, not a config error; see campaign.log / HANDOFF for detail.**

Both arms are Cartpole at identical env counts, so the difference isolates the camera.

## Block B — how many seeds does this question need?

_Fewer than 2 replicates so far._

## Block C — where does mass randomisation start to hurt?

| mass DR (kg) | n | mean reward | sd | steps/s |
|---:|---:|---:|---:|---:|
| ? | 4 | 21.47 | 0.28 | 139461 |

_Level is parsed from the Hydra override recorded with each run; 0.0 is the no-DR reference._

## Throughput and thermals

- 10 runs, 0.6 GPU-hours
- mean **96823 steps/s**, peak **205644**
- peak VRAM **6765 MiB** of 15,360 · peak ** 53 °C** · peak ** 91.54 W**

## Failures

| id | block | task | envs | rc |
|---|---|---|---:|---:|
| 0000 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 64 | 139 |
| 0001 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 128 | 139 |
| 0002 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 256 | 139 |
| 0003 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 512 | 139 |
| 0004 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 1024 | 139 |
| 0005 | A-cam | Isaac-Cartpole-Depth-Camera-Direct-v0 | 2048 | 139 |

Logs kept uncompressed at `logs/<id>.log` with the VRAM trace alongside.
