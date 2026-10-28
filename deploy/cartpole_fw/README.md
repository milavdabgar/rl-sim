# cartpole_fw: firmware and host for the cart-pole rig

| File | What it does |
|---|---|
| `CartPoleServer/CartPoleServer.ino` | Nano firmware: acceleration-commanded cart, pole encoder, soft limit, limit switches, homing |
| `host.py` | Protocol, the sim's observation from the rig's state, 50 Hz policy loop (`run`), live state (`check`) |
| `tests/test_host.py` | `host.py` against a fake Nano driving the sim twin: observation term for term, and a policy end to end |

Sim twin: `rlsim/cartpole_rig_env.py` (track `rail`). Policies: `rlsim/train_cartpole_rig.py`.

## Hardware

- **Drive:** NEMA17 on a 20T GT2 pulley, idler at the other end, about 1 m of open 6 mm GT2 belt clamped to the cart (not the BOM's 610 mm closed loop, which limits travel to +-82 mm: see the plan). TMC2209 in standalone mode, MS1 = MS2 = LOW (1/8 step, 40000 steps/m), current set for the motor.
- **Pins:** STEP D9 (must be Timer1), DIR D2, EN D5. Limit switches: - end on D3, + end on D4, wired normally closed to GND (a broken wire reads as pressed and stops the motor).
- **Pole:** AS5600 on I2C (A4/A5), diametric magnet on the end of the pole shaft, 0.5–3 mm gap.
- **Geometry the firmware assumes:** switches 162 mm from the rail centre, soft limit 147 mm (`X_SWITCH_M`, `X_SOFT_M`). If the built rig differs, change both the firmware constants and `track_geometry` in the sim, and retrain.

Flash: `arduino-cli compile --fqbn arduino:avr:nano deploy/cartpole_fw/CartPoleServer && arduino-cli upload -p /dev/ttyUSB0 --fqbn arduino:avr:nano deploy/cartpole_fw/CartPoleServer` (libraries: FastAccelStepper, AS5600 by Rob Tillaart).

## Protocol (2 Mbaud)

| Byte | Command | Reply |
|---|---|---|
| 0x01 | READY | 0x01 |
| 0x02 | GET_STATE | 21 bytes: uint32 t_us, float x_m, pole_rad (since tare), xdot_m_s, pole_vel_rad_s, uint8 flags (engaged, fault_min, fault_max, homed, braking) |
| 0x03 | SET_ACCEL + float32 m/s^2 | none; ignored until engaged and homed |
| 0x04 | ENGAGE | none; refused while a switch is pressed; clears faults |
| 0x05 | DISENGAGE | none |
| 0x06 | TARE_PENDULUM | 0x06 |
| 0x09 | HOME | 0x09 when homed and back at the centre; 0xEE on failure |

0xEE is also sent when a switch trips while engaged.

## Safety behaviour

- **Soft limit**, checked at 500 Hz and on every command: once the stopping distance at 15 m/s^2 reaches 147 mm, the cart brakes to rest regardless of the host, and pushes outward are refused while resting on the limit. This is the same rule as the sim's `soft_limit_accel`, so the policy trained with it.
- **Host timeout:** no command for 100 ms while engaged brakes the cart to rest.
- **Limit switches:** motor off, fault latched, homing lost. Move the cart off the switch by hand, then ENGAGE and HOME again.

## Power-on checks (before any policy)

1. `host.py check`: flags `e0 f0 h0`. Press each switch by hand: the matching fault flag shows (`f1`).
2. Engage and home (from a Python shell: `r = Rig(port); r.engage(); r.home()`): the cart creeps to the - switch at 3 cm/s, then moves to the centre, `x` reads 0 there. If it creeps toward the + switch, swap one motor coil pair (or invert DIR) and repeat: the + switch must be at +x.
3. **Pole sign:** with the pole hanging, tare (`check` does), then push the pole tip toward +x. `pole` must go **negative** (the sim's hinge axis). If it goes positive, set `POLE_SIGN = -1.0` in `host.py`.
4. **Pole scale:** turn the pole one full revolution by hand: `pole` changes by 360 deg.
5. **Soft limit:** from a shell, `r.accel(3.0)` and wait: the cart accelerates and stops at about +147 mm without touching the switch (flag `braking` goes 1 then 0). Repeat with `-3.0`.
6. Then `host.py run` with the policy. Tare only with the pole hanging still (`run` waits for 2 s below 0.05 rad/s): with a 0.05 rad zero error no policy can balance, since holding a 2.9 deg offset needs a steady cart acceleration that runs out of rail in about a second.

## Not yet checked on hardware

The fake-Nano test checks the bytes and the observation, not the AVR timing. On the bench, check that braking with `stopMove()` after `moveByAcceleration()` really decelerates at 15 m/s^2 (watch for missed steps at 0.8 m/s), and measure the command latency (send a step in acceleration, watch `xdot`) against the 0–60 ms the policies were trained on.
