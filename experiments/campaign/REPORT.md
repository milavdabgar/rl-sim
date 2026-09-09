# Isaac Lab campaign — status

_Regenerated 2026-09-09 08:07 IST. 56 of 79 experiments complete._

**6 experiment(s) exited non-zero — see the failures table below.**

## Block A — the Phase 0 gate: what does a depth camera cost?

| envs | no camera | depth camera | camera cost |
|---:|---:|---:|---:|

**All A-cam (depth camera) runs crashed — see Failures below. This is a renderer/driver bug, not a config error; see campaign.log / HANDOFF for detail.**

Both arms are Cartpole at identical env counts, so the difference isolates the camera.

## Block B — how many seeds does this question need?

30 replicates, identical config.

- mean final reward **22.97**, sd **0.40** (1.7% of mean)
- to detect a 10% shift at 80% power: **n ≈ 0 per arm**
- prior physics-DR attempts used **3**

## Block C — where does mass randomisation start to hurt?

| mass DR (kg) | n | mean reward | sd | steps/s |
|---:|---:|---:|---:|---:|
| 0.0 | 3 | 21.38 | 0.24 | 139879 |
| 0.5 | 2 | 22.80 | 0.28 | 138602 |
| 1.0 | 3 | 22.21 | 0.45 | 136417 |
| 3.0 | 3 | 21.76 | 0.17 | 141033 |
| 5.0 | 3 | 22.45 | 0.51 | 140850 |

_Level is parsed from the Hydra override recorded with each run; 0.0 is the no-DR reference._

## Throughput and thermals

- 50 runs, 8.1 GPU-hours
- mean **131018 steps/s**, peak **205644**
- peak VRAM **6765 MiB** of 15,360 · peak ** 53 °C** · peak ** 92.40 W**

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
