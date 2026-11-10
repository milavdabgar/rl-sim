# Rotary pendulum: wiring and printing

The build sheet for the bench. The firmware and host software are in this folder (README.md, host.py), and the
overall plan with parts and open questions is in `planning/BUILD_PLAN_DRONE_PENDULUM.md`. The rig is
ferrolho/rotary-inverted-pendulum printed unchanged (STLs in `references/rotary-inverted-pendulum/meshes`), because the
sim and the trained policy use its geometry.

## Wiring

```
  12 V 5 A SMPS
     │ (+)                                        Arduino Nano  (powered from the PC's USB; do NOT feed 12 V to VIN)
     ▼                                            ┌──────────────┐
  barrel jack ── rocker switch ──┬── 12 V rail    │          D9  ├──────────── STEP ─┐
                                 │                │          D2  ├──────────── DIR  ─┤
              100 µF/25 V  ══╪══ │ (+ to rail,    │          D5  ├──────────── EN   ─┤   TMC2209 module
              100 nF       ──┼── │  close to VM)  │          5V  ├──┬───────── VIO  ─┤   (MS1, MS2 -> VIO = 1/16)
                             │   │                │         GND  ├──┼──┬────── GND  ─┤   (TX, RX, CLK: leave open)
                             │   └──────────────────────────────────┼──┼────── VM   ─┤
  supply (−) ── GND rail ────┴───────────────────────────────────────┼──┴────── GND  ─┤  (power side)
                                                  │              │   │         1A 1B ├── coil A  (NEMA17)
                                                  │          A4  ├───┼──┐      2A 2B ├── coil B
                                                  │          A5  ├───┼──┼──┐         └
                                                  └──────────────┘   │  │  │
                                                                     │  │  │    AS5600 module (on the lid,
                                                         5V ─────────┴──┼──┼─── VCC     facing the magnet on
                                                         GND ───────────┼──┼─── GND     the pendulum shaft end,
                                                                        └──┼─── SDA     1-2 mm gap)
                                                                           └─── SCL
                                                                         GND ── DIR  (tie it; never leave it floating)
```

| From | To | Notes |
|---|---|---|
| Nano D9 | TMC2209 STEP | Must be D9 (FastAccelStepper uses Timer1 OC1A). |
| Nano D2 | TMC2209 DIR | |
| Nano D5 | TMC2209 EN | Active low; the firmware drives it. |
| Nano 5V | TMC2209 VIO, MS1, MS2; AS5600 VCC | MS1 = MS2 = HIGH is 1/16 microstepping, which `MICROSTEPS = 16` in the firmware expects. |
| Nano GND | TMC2209 logic GND, AS5600 GND, AS5600 DIR, **supply (−)** | One common ground. Without the supply-to-Nano ground the STEP pulses have no reference. |
| Nano A4 / A5 | AS5600 SDA / SCL | Keep under ~30 cm, twisted; route them so ±135° of arm travel never pulls them. |
| 12 V rail (after the switch) | TMC2209 VM | With 100 µF/25 V electrolytic + 100 nF ceramic across VM–GND, right at the module. |
| Motor coil pairs | TMC2209 1A/1B and 2A/2B | Find the pairs with a multimeter: low resistance (a few Ω) between the two wires of one coil. One pair to 1A/1B, the other to 2A/2B. If the arm turns the wrong way, swap the two wires of ONE coil (or flip `ACCEL_SIGN`). |
| TMC2209 TX, RX (PDN_UART), CLK | nothing | Open is right: internal clock, standstill current reduction. Do not bridge them (the DRV8825 habit of bridging RESET–SLEEP breaks a TMC2209). |

Before power:
- **Vref first.** Motor disconnected, 12 V on, measure the TMC2209 pot (or Vref pad) to GND and set **0.9 V**. The TMC2209 sets RMS current; 0.9 V is about 0.64 A RMS. The factory setting of 1.2-1.3 V can overheat the motor within minutes. After a few minutes of running, the motor must be warm but comfortable to hold: too hot, lower Vref; skipped steps or a drifting arm, raise it.
- **Never plug or unplug the motor while VM is on.** It can kill the driver.
- Polarity of the barrel jack and the electrolytic capacitor: check with a multimeter before closing the switch.
- Heatsink on the TMC2209 chip (it comes with most modules).

Power-on checks 1-5 are in `README.md` (READY reply and magnet, quarter turn reads ±1.571 rad, tare flips cos θ, positive action raises the arm angle, round-trip latency).

## Printing (Bambu P1S or similar, Bambu Studio)

| Part (STL) | Qty | Orientation | Supports | Notes |
|---|---|---|---|---|
| `base.stl` | 1 | open side up | tree | 70 mm tall; the cable slot is in the wall |
| `lid.stl` | 1 | top face down | tree | |
| `motor plate.stl` | 1 | flange down | none | |
| `arm.stl` | 1 | as exported (hub down) | tree | 5 mm D bore: test-fit on the motor shaft, it must press on firmly |
| `pendulum.stl` | 1 per rig + 1 spare | **flat face down** | none | pause before layer 21 for the tip mass (below) |

Settings: PLA (or PETG), 0.4 mm nozzle, **0.2 mm layers with a 0.2 mm first layer** (the Bambu Studio "0.20 mm Standard"
process), default walls and infill. The whole set is about 142 cm³ of model volume, well under 100 g of filament.

**Printed outside (alumni in Palanpur or a vendor), not in the lab:** send a sliced `.3mf` with the layer-21 pause
already added, plus the weighed discs (two per pendulum, in case one is rejected), and ask the person at the printer to
drop a disc in at the pause and resume. If they cannot attend the pause, print the pendulum without it and glue the disc
into the open pocket with CA glue; the result is the same mass and COM, only less tidy.

### Tip mass: the pause

Measured on `pendulum.stl`: lying flat-face down, the tip-mass pocket runs from **2.0 mm to 4.0 mm** above the bed, is
26 mm across, and is centred 64 mm from the pivot. With 0.2 mm layers, layer 20 ends at 4.0 mm with the pocket still
open and layer 21 is its first roof. So:

1. Slice, open the Preview, drag the layer slider to **layer 21 (Z = 4.20 mm)**, right-click the `+` and choose
   **Add pause**. Check the slider shows the pause marker at 21, not 20 or 22.
2. Print. When the printer pauses, drop the disc into the pocket. It must lie flat, sit **below the pocket's top edge
   (disc no thicker than 2.0 mm, no wider than 25.9 mm)**, and not move. A thicker or tilted disc is hit by the nozzle.
   A dab of glue stick under it is fine.
3. Resume. Layers 21 onwards seal it in.

Which disc: anything of **6-9 g** that fits (a 25 mm x 2 mm mild-steel disc is about 7.7 g). That range swings up
95-100% in the sim with the deployed policy; an empty pocket never does (`tip_mass_check.py`). Afterwards weigh the
pendulum and find its balance point on a knife edge, then:

```
venv/bin/python -m deploy.rotary_pendulum_fw.tip_mass_check --measured <mass kg> <balance point from the pivot, m>
```

It runs the weighed pendulum in the sim with all three shipped policies (`rotary_pendulum_WM8M`, `_WM8M_tip`, and
`_WM8M_tip_heavy` for a disc above 11 g) and prints the `host run` command to use, with a warning if even the best is
under 90%.

If the first layer height is not 0.2 mm, or a different layer height is used, recompute: the pause goes before the
first layer whose top is above 4.0 mm.
