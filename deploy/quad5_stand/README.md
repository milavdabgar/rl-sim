# quad5_stand: thrust and latency stand for the 5" quad

The stand measures the numbers that are still guesses in `rlsim/quad5/params.py` and `deploy/quad5_runtime/mapping.py`:

| Measured | Used by |
|---|---|
| Total thrust vs throttle channel (us) at a reference voltage | `FcConfig` thrust curve, through `run_quad --stand stand_fit.json` |
| Throttle send → motor response dead time | `params.latency` (plus the mocap delay) |
| Thrust time constant | `params.motor_tau` |
| Hover throttle and thrust at 2000 us | Betaflight `throttle_limit_percent`, so full stick is the policy's 2.5x hover cap |
| Motor-to-motor rpm spread | Health check of the props, bearings and ESC |

The whole quad is measured, not a single motor. It flies through Betaflight exactly as the policy does (MSP override of the throttle channel, acro, airmode), so the curve includes `throttle_limit`, the mixer, the ESC, the props and the frame's own blockage. With the throttle limit set to the policy's cap, full thrust is about 15 N, well inside the BOM's 5 kg load cell.

| File | What it does |
|---|---|
| `hx711_stream/hx711_stream.ino` | Arduino Nano firmware: streams one raw HX711 reading per line (no library) |
| `log_stand.py` | `calib`: load-cell counts per newton from a reference weight. `run`: the test (below) |
| `fit_stand.py` | Fits a run, writes `stand_fit.json`, prints warnings; `--write-params` patches `params.py` |
| `synth_stand.py` | A synthetic run with known truth, to check the fit without the stand |
| `tests/test_fit.py` | The fit recovers that truth |

## Hardware

- **Stand:** the 5 kg bar load cell bolted to a heavy base (at least 10 kg, or clamped to the bench). The quad is bolted to a plate on the free end with its thrust along the cell's axis, props at least one prop diameter from any surface. Either orientation works; the fit detects the sign.
- **HX711:** DOUT → D3, SCK → D2 on the Nano. Most green HX711 boards tie the RATE pin to GND, which gives 10 samples/s. Lift it or cut the trace and tie it to VCC for 80 samples/s.
- **Flight controller:** the Pi Zero 2 W on its flight UART, as in flight, so the measured dead time includes the same UART → MSP → Betaflight → ESC path. The Nano plugs into the Pi's USB.
- **Optional optical RPM sensor:** a cross-check of the DShot rpm on one motor. If the two disagree by a ratio, `motor_poles` is wrong.
- **Battery:** a charged 6S pack, the one you will fly. Write the pack and its charge in `--note`.

## Betaflight settings for the test

Use the flight settings from `deploy/quad5_runtime/README.md`, plus:

```
set dshot_bidir = ON
set motor_poles = 14                 # T-Motor 2306: 12N14P
set throttle_limit_type = SCALE
set throttle_limit_percent = 55      # first guess at the 2.5x hover cap; fit_stand.py tells you the correction
save
```

Before props go on, check in the configurator's Motors tab that all four motors report rpm and under 1% errors.

## Procedure

1. **Calibrate the load cell** (once per stand, and again if it is moved): `venv/bin/python -m deploy.quad5_stand.log_stand calib --lc /dev/ttyUSB0 --grams 500` with a weighed reference mass.
2. **Weigh the quad** all-up, with battery, Pi, tag plate and guards, on a kitchen scale.
3. **Run the test:**
   ```
   venv/bin/python -m deploy.quad5_stand.log_stand run --fc /dev/serial0 --lc /dev/ttyUSB0 \
       --out stand_runs/run1 --mass 0.62 --note "pack 2, 25.1 V, 5x4.8x3 props"
   ```
   It tares with the motors disarmed, then you arm with the radio, flip MSP override on and step back. It then runs:
   - 2 s at idle;
   - a static sweep, 1000 → 2000 → 1000 us in 50 us steps, 2.5 s each;
   - 40 throttle steps between 1500 and 1750 us (around hover), 0.4 s each.

   That is about 2 minutes. It logs the load cell at 80 Hz and the four DShot rpm plus battery voltage at 200 Hz. When it finishes, disarm and it tares again, so zero drift can be removed. Flipping override off or disarming stops it at any time. It also aborts if armed motors report no rpm.
4. **Fit:** `venv/bin/python -m deploy.quad5_stand.fit_stand stand_runs/run1`. If it says to change `throttle_limit_percent`, change it and repeat step 3, because the curve must be measured with the final limit.
5. **Repeat** with the pack at about 3.7 V/cell. The two curves should agree after the (V/V_ref)² correction. If they do not, the runtime's battery compensation needs a different exponent: that is a finding to report, not something to tune by hand.
6. **Use it:** fly with `run_quad <policy> --stand stand_runs/run1/stand_fit.json`; on hardware `run_quad` refuses to start without it. Re-fit with `--mocap-latency <s from the camera check> --write-params` to put mass, motor lag and latency into `params.py`. Retrain if the fit warns they fall outside the training ranges.

## How the fit works

- **Static sweep:** each level uses the last 1.5 s of its 2.5 s hold. The load-cell zero is interpolated between the two tares, and each level is scaled to V_ref = 24 V by (24 / V)². Up and down passes are averaged, and their difference is reported as hysteresis (heating, battery recovery).
- **k_T:** thrust per sum of rpm² over the same levels. It turns the fast rpm telemetry into a thrust trace. The HX711's 80 Hz and the mount's resonance are too slow for a 25 ms motor.
- **Steps:** each telemetry sample is stamped at the midpoint of its request and reply. For every edge, a first-order-plus-dead-time model is fitted to the thrust trace from the send time; the reports are medians over the 40 edges. Betaflight's RC smoothing of the throttle is part of the measured lag, which is right, since the policy goes through it too.

Check on a synthetic run (`synth_stand.py`: 12 ms dead time, 25 ms rpm lag, motors 3% apart, sagging pack, load cell with 20 Hz ringing, drift and inverted sign):

| | Truth | Fit |
|---|---|---|
| Thrust curve at 24 V (1100–2000 us) | — | within 0.05 N at every level |
| k_T | 1.50e-8 N/rpm² | 1.50e-8 |
| Dead time | 12 ms | 12.4 ms (IQR 1.3) |
| Thrust time constant | 25 ms (rpm) | 23.9 ms |

Thrust ∝ rpm², so its time constant is a little below the rpm's (25.6 ms up, 22.3 ms down). The sim's first-order thrust lag is randomized ±50–70%, which covers that difference.
