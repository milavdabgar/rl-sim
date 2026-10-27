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
| `mocap.py` | UDP pose receiver; velocity by low-passed differencing. The packet format is the contract for the camera node, which isn't written yet. |
| `safety.py` | Latching faults: mocap stale > 100 ms, geofence, tilt > 60°, speed > 3 m/s, battery < 19.8 V. A fault sends zero rates and 85% of hover thrust (a slow sink) until the pilot takes over. |
| `backends.py` | `SimBackend` decodes the channels the way Betaflight would and flies the MuJoCo per-motor + rate-PID plant. `HardwareBackend` talks to Betaflight over a UART, or over TCP to Betaflight SITL. |
| `run_quad.py` | The 50 Hz loop. Holds the pose it had when the pilot handed over, then follows `goto x y z yaw_deg` UDP messages on port 9871. |
| `tests/test_units.py` | MSP framing and parsing (including split and corrupted frames), mapping, safety latching. |

```bash
venv/bin/python -m deploy.quad5_runtime.tests.test_units
venv/bin/python -m deploy.quad5_runtime.run_quad results/policies/quad5_Q002 --sim --seconds 20
```

**Closed loop through the full channel encoding (SimBackend, Q001 and Q002):** holds within about 1 cm (Q002: 0.4 cm after the last step). Steps of 0.5–1.3 m with yaw changes settle in about 1 s.

## Betaflight setup the runtime assumes

- Acro mode with airmode. Rates type ACTUAL: center sensitivity = max rate, expo 0, max 344°/s roll/pitch and 172°/s yaw (the policy's 6/6/3 rad/s). `run_quad` refuses to start if `FcConfig.max_rate_rad_s` differs from the policy's.
- MSP override: `msp_override_channels_mask = 15` (channels 1–4) and the MSP OVERRIDE mode on a radio switch. The ELRS radio stays the master, and flipping the switch off hands control back.
- The Pi Zero 2 W's UART is on a free FC UART with MSP enabled at 921600 baud.

## Before the first flight

1. **Signs:** on Betaflight SITL or on the bench with props off, check each stick and gyro sign in `mapping.py` (roll, pitch, yaw). The SimBackend can't catch a sign error, because it decodes with the same table the runtime encodes with.
2. **Gyro units:** check that MSP_RAW_IMU's gyro is in deg/s on our firmware version (`msp.decode_raw_imu`).
3. **Thrust curve:** replace the placeholder in `FcConfig` (56 N · throttle²) with the stand measurement at a known voltage.
4. **Camera node:** write it to send `mocap.pack()` packets at 100+ Hz, and measure capture-to-receive latency (the policy is trained for 10–50 ms in total).
5. **First flight:** in the net, tethered. The pilot takes off by hand, hovers at about 1 m and flips the override switch, with a hand ready to flip it back.
