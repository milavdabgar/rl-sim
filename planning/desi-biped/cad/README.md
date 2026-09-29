# Desi-Lite D8108 knee / ankle-pitch actuator (first pass, 2026-09-29)

D8108 100KV outrunner driving a 15:1 printed single-disc cycloidal gearbox. Parametric CadQuery source:
`d8108_cycloid_actuator.py` (every dimension is a named constant at the top). Regenerate with

    python3 -m venv .venv && .venv/bin/pip install cadquery
    .venv/bin/python d8108_cycloid_actuator.py      # writes out/*.step, *.stl, *_top.svg, actuator_exploded.step

`out/mesh_check.png` shows the disc against the 16 ring pins over one full input turn (no interference).

## Parts (print in PLA+, 0.2 mm layers, 4 walls, 40 % gyroid; disc and housing flat on the bed)

| Part | Notes |
|---|---|
| motor_mount | back plate + skirt around the motor bell; slotted M3 (25-35 mm PCD) and M4 (32 mm PCD) motor holes |
| input_shaft | clamps the 8 mm motor shaft with an M3 grub screw; 1.2 mm eccentric cam for the 6701 |
| cycloid_disc | 15 lobes, 0.12 mm profile clearance; 6701 press fit; 6 output holes |
| housing | 16 printed ring pins (R 33 mm) + 6811 seat; 6 x M3 rim bolts tie mount / housing / cover |
| output_flange | 55 mm hub in the 6811; 6 x 6 mm dowel pins with MR106 rollers; 4 x M4 on 40 mm PCD to the next link |
| front_cover | retains the 6811 outer race |

## Hardware per actuator
1 x 6701 (12x18x4), 1 x 6811 (55x72x9), 6 x MR106 (6x10x3), 6 x 6 mm x 20 mm dowel pins, 1 x M3 grub
screw, 6 x M3 x 45 rim bolts (+ heat-set inserts), 4 x M4 link bolts. All are in the Stage 1 order.

## Known open items (check on the Stage 1 bench)
- Confirm the D8108 stator bolt pattern and shaft length against the real motor before printing the mount.
- Printed ring pins are the weak point; if the load-cell rig shows wear or skipping below 16 N·m, replace
  them with 6 mm steel dowels (same pin circle) or add MR106 rollers on the ring pins.
- Single disc = some vibration at speed; a second 180 deg disc is the next iteration if needed.
- Tune CLEAR / PROFILE_CLEAR to the printer after a test print of the disc + housing.
