# Desi-Lite biped: a 12-DOF RL-walking biped from Indian-retail parts

**Goal:** prove, with parts bought from Indian online stores and a GST invoice, that the lab can
build its own robot actuators and electronics and make a simulation-trained policy walk on real
hardware. The robot's measured limits then become the evidence for importing RobStride motors for
the full-size LeRobot humanoid.

**Base design:** [Berkeley Humanoid Lite](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite),
cloned to `references/berkeley-humanoid-lite`, MIT code and CC BY-SA hardware.
- **Actuators:** 3D-printed 15:1 cycloidal gearboxes, an AS5600 encoder, and an ST B-G431B-ESC1
  driver running the open Recoil firmware, over CAN.
- **Printing:** the largest printed part fits a 200 mm printer, so the lab's P1S can print
  everything.
- **Software:** the repo ships Isaac Lab training tasks (Isaac Sim 5 compatible) and
  sim-to-real deployment code.
- **Pretrained policies:** `checkpoints/policy_biped_50hz.onnx` and others.
- **Proof it walks:** the 12-DOF biped walks with a **5 N·m effort limit** per joint
  (`configs/policy_biped_50hz.yaml`).

## The one substitution: the motor

Berkeley uses a MAD Components M6C12 150KV ($129, imported). The Indian substitute is a
**5010 360KV** brushless motor (Robu, Rs. 1,377 incl. GST). It has the same 14 pole pairs, and
Berkeley's docs cover a 5010 variant.

| | M6C12 150KV (Berkeley) | 5010 360KV (India) |
|---|---|---|
| Torque constant ≈ 8.27/KV | 0.055 N·m/A | 0.023 N·m/A |
| Output at 20 A, 15:1, ~90% eff. | ~15 N·m | **~6 N·m** |
| Needed by the biped policy | 5 N·m | 5 N·m |

- **Meets the need on paper, with a thin margin.**
- **Fallbacks:** a higher gear ratio (Berkeley's cycloid is typically ~20:1, giving about 8 N·m)
  or a lower-KV motor. Both are decided by the Stage A measurements, not by guesswork.
- **These are estimates,** from the rule-of-thumb torque constant and the driver's 20 A limit in
  Berkeley's `motor_configuration.json`.

## Parts per actuator (Indian sources)

| Part | Source | Rs. |
|---|---|---|
| 5010 360KV motor | Robu (verified 2026-09-28) | 1,377 |
| ST B-G431B-ESC1 driver (CAN, FOC) | Evelta Rs. 2,790.70 incl. GST (**sold out**); also element14 India, DigiKey India, Mouser India | ~2,800 |
| AS5600 encoder + magnet | Robokits (verified) | 280 |
| Bearings: MR106-2RS, 6701-2RS (x2), 6811ZZ (x2) | Amazon.in, MISUMI India | ~1,200 (est.) |
| Screws, heat-set inserts, M4 standoff | local / Amazon.in | ~300 (est.) |
| PLA ~0.12 kg + cables/connectors | Robu / Amazon.in | ~550 (est.) |
| **Per actuator** | | **~6,500** |

## Whole robot (12 DOF + 2 spare actuators)

| Item | Rs. |
|---|---|
| 14 actuators | ~91,000 |
| Structure PLA (~2 kg) | ~2,500 |
| Raspberry Pi 5 8 GB (on-board policy) | 8,500 |
| IMU (BNO085) | ~2,600 |
| USB-CAN adapter (Robu / Amazon.in) | ~2,500 |
| 6S LiPo + 24 V bench supply + e-stop + wiring | ~13,000 |
| **Total** | **~1.2 lakh** (fits inside Neel's Rs. 1.55 lakh) |

The P1S and the safety gantry are shared with the testbeds and humanoid projects.

## Stages and go/no-go gates

**0. Simulation feasibility.**
- **When:** before buying anything, on the RTX 5080.
- **What:** train Berkeley's 12-DOF biped task in our Isaac Lab setup, with joint torque capped at
  what the 5010 actuator can deliver, and randomise around it.
- **Gate:** stable walking at the Indian motor's torque limit.

**A. One actuator on the bench (~Rs. 10k, ~2 weeks).**
- **What:** measure peak and continuous torque, backlash, command-to-motion latency, and heat
  over a 30-minute duty cycle.
- **Gate:** at least 5 N·m peak with margin, and backlash and latency within the simulator's
  randomisation ranges.

**B. Two-joint leg on a vertical rail (+~Rs. 15k).**
- **What:** a simulation-trained squat and hop policy deployed on real hardware.
- **Gate:** the first sim-to-real success on a legged mechanism.

**C. Full 12-DOF biped (the remainder).**
- **What:** stand, then walk under the gantry, using the Stage A measurements in training.
- **Gate:** repeatable walking.

## What this proves, and why it makes the import case

- **Proves:** the team can build actuators, motor-driver firmware, a CAN control stack, and a
  measure-then-randomise sim-to-real pipeline that makes a biped walk. That is the whole
  capability stack of a robotics company, shown on about Rs. 1.2 lakh of Indian parts.
- **Limits it will expose,** measured rather than argued:
  - roughly 5-6 N·m joints
  - printed-gearbox backlash that grows with wear (Berkeley reports this after 60 hours)
  - no payload budget for the SO-101 arms
  - too weak for running or jumping
- **The case:** each of those limits is exactly what RobStride's 17-60 N·m metal-geared actuators
  remove, so the Stage C report becomes the justification for importing them for the full-size
  LeRobot humanoid.
