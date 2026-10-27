# Drone + testbeds work list (focus from 2026-10-28)

The humanoid is done enough for now: robot candidates C355 (all skills), C361 (push), C350/C363 (touch), with deploy/desi_runtime. Its training queue runs only as GPU filler.

## Drone (Darshan): 5" quad, Kakute H7 + Betaflight, Pi Zero 2 W, lab mocap

- [x] Batched GPU sim + PPO (`rlsim/quad5`). Q001 holds position to 0.4 cm nominal and 5.5 cm randomized, with 0% crashes.
- [ ] Smoother thrust: penalize thrust jitter and train longer (Q002); compare with Q001 on the eval.
- [ ] Sim-to-sim check: fly the ONNX in an independent simulator (MuJoCo quad driven by per-motor thrust, with a modelled Betaflight rate PID instead of the first-order lag).
- [ ] Robot runtime for the Pi Zero 2 W: mocap pose in (UDP), MSP out to Betaflight (MSP_SET_RAW_RC in acro, or MSP2 override), safety (geofence, tilt, link loss, kill switch on the radio). Test against Betaflight SITL.
- [ ] Thrust/latency stand procedure: what to log (load cell, RPM via bidirectional DShot, command timestamps) and a fit script that writes `params.py` values.
- [ ] Baseline: Betaflight/PX4-style cascaded PID position controller in the same sim, for the latency comparison the project promises.

## Testbeds

- Rotary pendulum (DIY NEMA17 + TMC2209 + AS5600 + Arduino Nano; ST STEVAL-EDUKIT01 reference)
  - [x] Sim env + SAC swing-up with latency (`rlsim/rotary_pendulum_env.py`) and real serial interface (`rlsim/rotary_pendulum_real_interface.py`)
  - [ ] Check that firmware exists for our exact parts (Nano + TMC2209 step/dir + AS5600 over I2C), speaking the interface's protocol; write it if not
  - [ ] Re-check the policy against our rig's dimensions once the CAD is fixed
- Cart-pole (belt-driven cart on an MGN12 400 mm rail, NEMA17 + GT2, limit switches)
  - [ ] Sim twin with the rail length, belt drive (velocity/acceleration-commanded stepper), end stops
  - [ ] Swing-up + balance policy under latency, same recipe as the pendulum
  - [ ] Firmware + host interface (shares the pendulum's protocol)
- SO-101 arm pair
  - [x] Sim env + pick-and-place work (`rlsim/so101_env.py`, `so101_pickplace_env.py`)
  - [ ] Decide the first real task (LeRobot teleop data + ACT, or RL reach) and a runtime path
