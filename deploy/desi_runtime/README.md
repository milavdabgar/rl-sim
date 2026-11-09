# desi_runtime: running the exported policies on Desi-Lite

```
sensors -> RobotState -> ObsBuilder -> ONNX policy (25 Hz) -> q* = default + 0.25 a -> PD in the motor drivers
              ^ backend (MuJoCo / hardware)    ^ spec from the run's env.yaml        ^ Controller: modes + safety
```

| File | What it does |
|---|---|
| `spec.py` | Loads `results/policies/desi_<ID>.onnx` and the `deploy` block in its `.json`. That block holds the obs terms in order, joint order, default pose, action scale, kp/kd, effort limits, command ranges and task constants. `experiments/campaign/export_onnx.py` writes it from the training run's `params/env.yaml`. |
| `obs.py` | Rebuilds the training observation term by term, and refuses a policy with an unknown term. Also includes the TouchWalk goto command in numpy. |
| `controller.py` | The DAMP / STAND / POLICY state machine. Faults latch into DAMP: tilt over 50°, NaN, a joint above 25 rad/s, or 5 late ticks in a row. Commands are clipped to the training ranges and rate-limited. Optional heading hold (H2, `SafetyCfg.heading_hold_k`, use 1.0): closed-loop yaw on the IMU's relative yaw, so a straight walk stays straight and a commanded turn rate is actually tracked. |
| `backends/mujoco_backend.py` | Closed-loop MuJoCo with the Desi 8108 build: torque limits, armature, +0.3 kg motors. PD is applied implicitly, as in Isaac, with optional latency and weaker motors. A gantry option holds the base during STAND. |
| `backends/hardware.py` | Raspberry Pi 5 + USB-CAN + Recoil drivers + BNO085. It handles calibration, IMU mounting and stale-motor detection. **CAN frame encode/decode is still to do**: copy the frame layout from the Recoil firmware. |
| `run_robot.py`, `imu_bno085.py`, `calibration_template.yaml` | Operator console, IMU driver, joint calibration file. |
| `sim2sim.py` | Runs a policy through the whole runtime in MuJoCo and reports falls and speed. |
| `tests/test_units.py` | Offline checks: obs layouts of every exported policy, gravity, goto, safety latching, IMU mounting. |
| `tests/test_obs_parity.py` | Compares the obs builder value by value against an Isaac dump from `experiments/campaign/obs_parity_dump.py`. |

```bash
venv/bin/python -m deploy.desi_runtime.tests.test_units
venv/bin/python -m deploy.desi_runtime.sim2sim results/policies/desi_C329 --vx 0.4 --seconds 20 --episodes 10 \
    --latency-ms 20 --effort-scale 0.8 --push 0.5
```

## Verified (2026-10-22)

- **Obs parity with Isaac:** C339 (all-skills), C329 (kick-resistant walking) and C338 (walk to table + touch) were checked over 250 steps each.
  - Every term matches to within 7e-7.
  - ONNX matches the torch policy's actions to within 2e-4.
- **Sim-to-sim in MuJoCo:** 10 episodes of 20 s at a 0.4 m/s command, nominal and then with 20 ms latency, motors 20% weaker and kicks of up to 0.5 m/s:

  | Policy | Nominal | Latency + weak motors + kicks |
  |---|---|---|
  | C329 kick-resistant | 0/10 falls, 0.44 m/s | 0/10 falls, 0.43–0.46 m/s |
  | C344 kick-resistant (from C329) | 0/10 falls, 0.43 m/s | 1/10 falls, 0.44 m/s |
  | C361 kick-resistant (stage 2 + tracking x3, from C329) | 0/10 falls, 0.45 m/s | 1/10 falls, 0.43 m/s |
  | C322 all-skills | 0/10 falls, 0.31 m/s | 0/10 falls, 0.30–0.33 m/s |
  | C345 all-skills (stage 2, from C325) | 0/10 falls, 0.36 m/s | 1/10 falls, 0.36 m/s |
  | C352 all-skills (stage 2, from C345) | 0/10 falls, 0.35 m/s | 2/10 falls, 0.37 m/s |
  | C355 all-skills (stage 2 + tracking x3, from C345) | 0/10 falls, 0.36 m/s | 1/10 falls |
  | C325 all-skills | 0/10 falls, 0.31 m/s | 3/10 falls |
  | C339 all-skills | 0/10 falls, but **0.02 m/s** | 4/10 falls |

  C339 doesn't walk in Isaac either, which led to the 2026-10-22 queue revision in `experiments/campaign/SCHEDULE.md`.
- **Candidates for the first robot tests:** C329 for walking and C322 for walking with crouch and reach.

## Before the first powered test

1. Fill in `RecoilBus.encode_setpoint` / `decode_feedback` from the firmware.
2. Measure each joint's direction, offset and limits into `calibration.yaml`.
3. Check the IMU mounting with the robot tilted by hand: projected gravity should read about (0, 0, -1) when upright, and +x when the nose pitches down.
4. On the gantry, go DAMP → STAND → POLICY at zero command, and keep a hand on DAMP.

At the harsher stage-2 conditions (30 ms, motors 30% weaker, kicks of 0.75 m/s), C329, C344 and C361 all fall in 7/10 episodes, so neither is ready for a robot that slow.
For all-skills policies at 30 ms latency, motors 30% weaker and 0.5 m/s kicks, C345 falls in 5/10 episodes, C355 in 4/10 and C322 in 7/10.

**Open issue (2026-10-23):** the touch policies output huge raw actions (C338 averages |a| = 17, up to 84), so q* = default + 0.25·a sits far past the joint limits and the motors run at their torque limit. The walking policies are milder (C329 averages 4.6). Before running a touch policy on the robot, check in MuJoCo that clipping q* to the calibrated limits doesn't change its behavior.

## Heading hold, sim2sim (2026-11-09)

C398 (`results/policies/desi_C398`, exported from model_11999), 20 ms latency, 0.8x motors, 0.5 m/s pushes, 10 x 20 s:

| Command | Hold off | Hold on (K = 1) |
|---|---|---|
| vx 0.4 straight | 0/10 falls, heading drift up to 17° | 0/10 falls, drift within 1° |
| vx 0.3, wz +0.3 | 0/10, turns ~0.84 rad/s (Isaac: 0.96) | 0/10, turns 0.30 rad/s |
| vx 0.3, wz -0.3 | 0/10 | 1/10 (same push seed in both runs; within noise) |

Open loop, C398 turns about 3x faster than commanded, in both simulators, so that comes from the policy itself, not the
deployment code. With the hold, the operator's yaw rate moves a target heading, and the policy is fed
K x heading error, which fixes the turn rate. Videos: `results/videos/desi/desi_C398_sim2sim_h2_{s2s,turn}.mp4`.

```bash
venv/bin/python -m deploy.desi_runtime.sim2sim results/policies/desi_C398 --vx 0.4 --episodes 10 --heading-hold 1.0 \
    --latency-ms 20 --effort-scale 0.8 --push 0.5
```
