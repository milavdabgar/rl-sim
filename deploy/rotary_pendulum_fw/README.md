# Rotary pendulum firmware (Arduino Nano + TMC2209 + AS5600)

`LowLevelServer/` is the low-level server from [ferrolho/rotary-inverted-pendulum](https://github.com/ferrolho/rotary-inverted-pendulum) (MIT, commit 702ca93). It was written for exactly our parts and speaks the protocol `rlsim/rotary_pendulum_real_interface.py` already implements. The server samples the encoder and stepper at 500 Hz, answers state requests, and runs an onboard acceleration-mode motion planner (FastAccelStepper). It also brakes on its own past ±125°.

**Two fixes against upstream** (marked `rl-sim` in the source):

| Fix | Upstream | Effect | Now |
|---|---|---|---|
| Microstep count in the rad↔step helpers | `StepperUtils.h` hard-codes 1600 steps/rev (1/8), while the sketch runs the TMC2209 at 1/16 (3200 steps/rev) | `GET_STATE` reports the arm angle 2× too large (velocities are right), and position-mode targets move half as far | `MICROSTEPS` lives once in `StepperUtils.h` |
| Arm velocity cap | 5 rad/s | The real arm could run faster than anything the policy saw in training | 3.5 rad/s, the sim's `MAX_VELOCITY_RAD_S` |

## Wiring

| Nano pin | Goes to |
|---|---|
| D9 | TMC2209 STEP. Must be D9: FastAccelStepper needs Timer1 OC1A. |
| D2 | TMC2209 DIR |
| D5 | TMC2209 EN |
| A4 / A5 | AS5600 SDA / SCL |
| 5V / GND | AS5600 VCC / GND, TMC2209 VIO / GND |

TMC2209 settings:
- MS1 and MS2 both tied HIGH, for 1/16 microstepping. If you change it, change `MICROSTEPS`.
- Vref about 0.9 V (0.64 A RMS for the 17HS4023).
- VM from the 12 V rail.

The AS5600's diametric magnet sits on the pendulum shaft end, 1–2 mm from the chip.

## Build and flash

```
arduino-cli core install arduino:avr
arduino-cli lib install FastAccelStepper AS5600        # AS5600 = RobTillaart's library
arduino-cli compile --fqbn arduino:avr:nano deploy/rotary_pendulum_fw/LowLevelServer
arduino-cli upload  --fqbn arduino:avr:nano -p /dev/ttyUSB0 deploy/rotary_pendulum_fw/LowLevelServer
```

Compiled here with arduino:avr 1.8.8: 18.2 KB flash (59%), 1.1 KB RAM (52%). On a clone with the old bootloader, use `--fqbn arduino:avr:nano:cpu=atmega328old`. The link runs at 2 Mbaud, which CH340 and FT232 Nanos both handle.

## Protocol (host → board, little-endian)

| Byte | Command | Reply |
|---|---|---|
| 0x01 | READY | 0x01 |
| 0x02 | GET_STATE | 20 bytes: u32 time µs, f32 arm rad, f32 pendulum rad, f32 arm rad/s, f32 pendulum rad/s (signs flipped to the sim frame) |
| 0x03 + f32 | SET_ACCEL, arm rad/s² | — |
| 0x04 / 0x05 | ENGAGE / DISENGAGE motor | — |
| 0x06 | TARE pendulum (do it while it hangs at rest) | 0x06 |
| 0x07 + f32 | SET_TARGET, arm rad (position mode) | — |
| 0x08 | ZERO arm step counter | 0x08 |

`deploy/rotary_pendulum_fw/tests/test_protocol.py` runs the host interface against a fake serial port that answers like this firmware: framing, scaling, sign flips, the hang-tare → upright convention and action clipping. The firmware's own logic has no test until it runs on a board.

## First power-on checks

1. Send READY and get 0x01 back. The board waits for the AS5600 magnet before it answers anything, so no reply usually means a missing magnet.
2. Disengaged, turn the arm by hand a quarter turn and send GET_STATE: it must read ±1.571 rad. If it reads 3.14, microstepping and `MICROSTEPS` disagree.
3. Let the pendulum hang, send TARE, then lift it upright by hand: the interface's cos(θ) goes from −1 to +1.
4. Check the signs against the sim: a small positive *policy action* must increase the reported arm angle. The firmware negates GET_STATE but applies SET_ACCEL to its raw step count, so the host sends commands negated (`ACCEL_SIGN = -1` in `rotary_pendulum_real_interface.py`). That was read from the source, not checked on a rig; if this check fails, flip `ACCEL_SIGN`, not the firmware. Upstream's own host sends the command un-negated while its probe scripts negate the measured velocity, so the two may disagree there.
5. Measure the round-trip latency at 50 Hz and compare it with the training range in `train_rotary_pendulum.py`. Upstream measured about 15 ms of firmware lag after its planning-window change.
