# quad5_runtime: flying the quad5 policies on the 5" lab quad

```
mocap (UDP, 40-byte pose packets) ─┐
FC gyro + battery (MSP replies) ───┴─> ObsBuilder ─> ONNX policy (50 Hz) ─> thrust + body rates ─> RC channels ─> MSP_SET_RAW_RC ─> Betaflight acro
                                         (rlsim/quad5/obs_np.py, same code as the sim checks)
```

| File | What it does |
|---|---|
| `msp.py` | MSP v1 framing and parser; SET_RAW_RC, RAW_IMU (gyro), ANALOG (battery). |
| `mapping.py` | Action → AETR channels: rates through Betaflight's linear rates, thrust through the measured thrust curve with (V/V_ref)² battery compensation. Holds the FLU ↔ Betaflight sign tables. |
| `mocap.py` | UDP pose receiver; velocity by low-passed differencing. The packet format is the contract with the camera node (`deploy/lab_mocap/node.py`). |
| `safety.py` | Latching faults: mocap stale > 100 ms, geofence, tilt > 60°, speed > 3 m/s, battery < 19.8 V. A fault sends zero rates and 85% of hover thrust (a slow sink) until the pilot takes over. |
| `sitl_check.py` | Stick and gyro sign/unit check against real Betaflight code (SITL), closed loop. |
| `backends.py` | `SimBackend` decodes the channels the way Betaflight would and flies the MuJoCo per-motor + rate-PID plant. `HardwareBackend` talks to Betaflight over a UART, or over TCP to Betaflight SITL. |
| `run_quad.py` | The 50 Hz loop. Holds the pose it had when the pilot handed over, then follows `goto x y z yaw_deg` UDP messages on port 9871. |
| `tests/test_units.py` | MSP framing and parsing (including split and corrupted frames), mapping, safety latching. |

```bash
venv/bin/python -m deploy.quad5_runtime.tests.test_units
venv/bin/python -m deploy.quad5_runtime.run_quad results/policies/quad5_Q003 --sim --seconds 20
```

**Closed loop through the full channel encoding (SimBackend, Q001 and Q002):** holds within about 1 cm (Q002: 0.4 cm after the last step). Steps of 0.5–1.3 m with yaw changes settle in about 1 s.

## Betaflight setup the runtime assumes

- Acro mode with airmode. Rates type ACTUAL: center sensitivity = max rate, expo 0, max 340°/s roll/pitch and 170°/s yaw (the policy's 6/6/3 rad/s rounded to Betaflight's 10°/s steps). `run_quad` refuses to start if `FcConfig.max_rate_rad_s` differs from the policy's by more than 2%.
- MSP override: `msp_override_channels_mask = 15` (channels 1–4) and the MSP OVERRIDE mode on a radio switch. The ELRS radio stays the master, and flipping the switch off hands control back.
- The Pi Zero 2 W's UART is on a free FC UART with MSP enabled at 921600 baud.

## Before the first flight

1. **Signs:** done on Betaflight 4.5 SITL (`sitl_check.py`, below). On the real quad, still check in the configurator that the 3D model follows the board when you tilt it (board alignment), and that the motors spin the way the configurator's motor diagram shows.
2. **Gyro units:** done on SITL: MSP_RAW_IMU's gyro is deg/s x 16.4 on 4.5 (`msp.decode_raw_imu`). If the real FC runs another major version, rerun `sitl_check.py` on that branch.
3. **Thrust curve, dead time, motor lag:** measure them on the stand (`deploy/quad5_stand`) and fly with `run_quad ... --stand stand_fit.json`. On hardware `run_quad` refuses to start without it, because the built-in 56 N · throttle² curve is a guess.
4. **Camera node:** `deploy/lab_mocap` (see its README). Check it against taped floor marks and measure capture-to-receive latency (the policy is trained for 10–50 ms in total).
5. **First flight:** in the net, tethered. The pilot takes off by hand, hovers at about 1 m and flips the override switch, with a hand ready to flip it back.

## Betaflight SITL check

Build once (no sudo; the ARM toolchain goes into the repo's own tools folder, and newer gcc needs one warning relaxed):

```
git clone --depth 1 --branch 4.5-maintenance https://github.com/betaflight/betaflight.git ~/code/betaflight-sitl
cd ~/code/betaflight-sitl && make arm_sdk_install
make TARGET=SITL -j16 EXTRA_FLAGS="-Wno-error -Wno-unterminated-string-initialization"
```

Then `venv/bin/python -m deploy.quad5_runtime.sitl_check`. It configures SITL like the real quad (ACTUAL rates, AUX1 arm, AUX2 MSP override on channels 1-4), arms it with the "radio" (SITL's UDP RC input), and closes the loop with a rate-only plant in Betaflight's QUADX layout. It found two bugs that the SimBackend couldn't catch (fixed 2026-10-28):

- `MSP_RAW_IMU` gyro is deg/s x 16.4, not deg/s: `gyroRateDps()` divides the already-scaled value by the gyro scale again. The runtime would have read rates 16x too high.
- Betaflight's internal gyro axes are already FLU, so `gyro_sign` is (1, 1, 1). Only the yaw *stick* is inverted (rc.c negates yaw input). The old (1, 1, -1) would have fed the policy a flipped yaw rate.

Result after the fixes: commanded 1 rad/s on each axis settles at 1.00 / 1.00 / 1.03 rad/s, and 2 rad/s body rates read back as 2.0 on each axis.
