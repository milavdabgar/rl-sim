"""Desi-Lite knee / ankle-pitch actuator: D8108 100KV outrunner + 15:1 printed cycloidal gearbox.

First-pass parametric design (CadQuery) -- meant to be printed, measured on the Stage 1 bench and
iterated; every dimension is a named parameter below. Exports STEP (editable in FreeCAD / Onshape /
Fusion) and STL per part into ./out/, plus an exploded-assembly STEP and preview SVGs.

Architecture (stator-fixed outrunner driving a single-disc cycloid):
  motor_mount   back plate; D8108 stator base bolts to it through slotted holes (fits the common 8108
                patterns: M3 on 25-35 mm PCD, M4 on 32 mm PCD -- confirm with the real motor)
  input_shaft   clamps the motor's 8 mm shaft (M3 grub screw) and carries the eccentric cam (e=1.2 mm)
                that runs in a 6701 bearing (12x18x4) pressed into the disc
  cycloid_disc  15 lobes, true cycloid profile for 16 ring pins; 6 output holes sized pin + 2e
  housing       ring of 16 printed pins (pin circle R=33 mm) + seat for the 6811 output bearing (55x72x9)
  output_flange 6 output pins (6 mm steel pins or M6 screws) carrying MR106 rollers (6x10x3) through the
                disc holes; its 55 mm hub sits in the 6811 bearing; M4 holes on 40 mm PCD for the link
  front_cover   retains the 6811 outer race
Reduction = lobes = N_PINS - 1 = 15 (disc turns backwards at 1/15 of input speed).
Torque target: 16 N·m continuous (sim: knee/ankle p99 demand 13-15 N·m, Berkeley's printed cycloid is
rated for its 6512 motor's ~15 N·m).
Bearings per actuator: 1 x 6701, 1 x 6811, 6 x MR106 (all already in the verified Stage 1 order).
"""
import math
from pathlib import Path

import cadquery as cq

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

# ---------------- parameters (mm) ----------------
MOTOR_OD, MOTOR_H, MOTOR_SHAFT = 86.8, 26.6, 8.0      # T-Motor BE8108-class 100KV (240 g)
N_PINS = 16                                           # ring pins -> 15:1
PIN_CIRCLE_R = 33.0                                   # ring pin circle radius
PIN_R = 3.0                                           # printed ring-pin radius
ECC = 1.2                                             # eccentricity
DISC_T = 8.0                                          # cycloid disc thickness
CLEAR = 0.15                                          # print clearance on sliding fits
PROFILE_CLEAR = 0.12                                  # disc profile offset from the ideal (backlash for printed parts)
B6701 = (12.0, 18.0, 4.0)                             # eccentric bearing ID, OD, width
B6811 = (55.0, 72.0, 9.0)                             # output bearing
MR106 = (6.0, 10.0, 3.0)                              # output roller bearing
N_OUT, OUT_PCD_R = 6, 18.0                            # output pins
WALL = 3.0
HOUSING_OD = max(MOTOR_OD, B6811[1] + 2 * WALL) + 4.0  # ~91 mm
LINK_BOLT_PCD, LINK_BOLT_D = 40.0, 4.3                 # M4 clearance holes to the next link


# ---------------- cycloid profile ----------------
def cycloid_points(n=720):
    R, Rr, e, N = PIN_CIRCLE_R, PIN_R + PROFILE_CLEAR, ECC, N_PINS  # equidistant offset -> clearance
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        psi = math.atan2(math.sin((1 - N) * t), (R / (e * N)) - math.cos((1 - N) * t))
        x = R * math.cos(t) - Rr * math.cos(t + psi) - e * math.cos(N * t)
        y = -R * math.sin(t) + Rr * math.sin(t + psi) + e * math.sin(N * t)
        pts.append((x, y))
    return pts


def cycloid_disc():
    assert PIN_CIRCLE_R / (ECC * N_PINS) > 1.0, "profile would self-intersect (reduce ECC or N_PINS)"
    disc = cq.Workplane("XY").polyline(cycloid_points()).close().extrude(DISC_T)
    disc = disc.faces(">Z").workplane().hole(B6701[1] - 0.05)                  # press fit 6701
    hole_d = MR106[1] + 2 * ECC + 2 * CLEAR
    pts = [(OUT_PCD_R * math.cos(2 * math.pi * k / N_OUT), OUT_PCD_R * math.sin(2 * math.pi * k / N_OUT))
           for k in range(N_OUT)]
    return disc.faces(">Z").workplane().pushPoints(pts).hole(hole_d)


def housing():
    h = DISC_T + 2.0 + B6811[2] + 2.0                  # disc gap + bearing seat
    body = cq.Workplane("XY").circle(HOUSING_OD / 2).extrude(h)
    ring_r = PIN_CIRCLE_R + PIN_R + 0.2                # pocket that the pins stand in
    body = body.cut(cq.Workplane("XY").circle(ring_r).extrude(DISC_T + 2.0))
    pins = cq.Workplane("XY").pushPoints(
        [(PIN_CIRCLE_R * math.cos(2 * math.pi * k / N_PINS), PIN_CIRCLE_R * math.sin(2 * math.pi * k / N_PINS))
         for k in range(N_PINS)]).circle(PIN_R).extrude(DISC_T + 2.0)
    body = body.union(pins)
    seat = cq.Workplane("XY").workplane(offset=DISC_T + 2.0).circle(B6811[1] / 2 - 0.05).extrude(B6811[2] + 2.0)
    body = body.cut(seat)
    # 6 M3 through-holes on the rim to bolt housing + mount + cover together
    rim = [((HOUSING_OD / 2 - 3.5) * math.cos(2 * math.pi * k / 6 + math.pi / 6),
            (HOUSING_OD / 2 - 3.5) * math.sin(2 * math.pi * k / 6 + math.pi / 6)) for k in range(6)]
    return body.faces(">Z").workplane().pushPoints(rim).hole(3.3)


def motor_mount():
    t = 5.0
    plate = cq.Workplane("XY").circle(HOUSING_OD / 2).extrude(t)
    plate = plate.faces(">Z").workplane().hole(MOTOR_SHAFT + 6.0)             # shaft + bearing boss clearance
    # radial slots at 45 deg for M3 on 25-35 mm PCD, round M4 holes at 0/90/180/270 on 32 mm PCD
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        slot = (cq.Workplane("XY").center(15.0 * math.cos(a), 15.0 * math.sin(a))
                .slot2D(10.0 + 3.4, 3.4, angle=math.degrees(a)).extrude(t))
        plate = plate.cut(slot)
    m4 = [(16.0 * math.cos(k * math.pi / 2), 16.0 * math.sin(k * math.pi / 2)) for k in range(4)]
    plate = plate.faces(">Z").workplane().pushPoints(m4).hole(4.3)
    rim = [((HOUSING_OD / 2 - 3.5) * math.cos(2 * math.pi * k / 6 + math.pi / 6),
            (HOUSING_OD / 2 - 3.5) * math.sin(2 * math.pi * k / 6 + math.pi / 6)) for k in range(6)]
    plate = plate.faces(">Z").workplane().pushPoints(rim).hole(3.3)
    # stand-off skirt that clears the motor bell (motor height + 1 mm gap)
    skirt = (cq.Workplane("XY").workplane(offset=-(MOTOR_H + 1.0))
             .circle(HOUSING_OD / 2).circle(MOTOR_OD / 2 + 1.0).extrude(MOTOR_H + 1.0))
    return plate.union(skirt)


def input_shaft():
    boss_l = 6.0
    base = cq.Workplane("XY").circle(MOTOR_SHAFT / 2 + 4.0).extrude(boss_l)   # clamp collar
    cam = (cq.Workplane("XY").workplane(offset=boss_l).center(ECC, 0)
           .circle(B6701[0] / 2 - 0.02).extrude(B6701[2] + 0.5))               # eccentric under 6701 ID
    shaft = base.union(cam)
    shaft = shaft.cut(cq.Workplane("XY").circle(MOTOR_SHAFT / 2 + CLEAR / 2).extrude(boss_l + B6701[2] + 1))
    grub = cq.Workplane("YZ").workplane(offset=0).center(0, boss_l / 2).circle(1.3).extrude(MOTOR_SHAFT)
    return shaft.cut(grub)


def output_flange():
    hub_h = B6811[2]
    flange = cq.Workplane("XY").circle(B6811[0] / 2 - 0.02).extrude(hub_h)    # sits in 6811 ID
    flange = flange.union(cq.Workplane("XY").workplane(offset=hub_h).circle(B6811[0] / 2 + 4.0).extrude(4.0))
    pins = [(OUT_PCD_R * math.cos(2 * math.pi * k / N_OUT), OUT_PCD_R * math.sin(2 * math.pi * k / N_OUT))
            for k in range(N_OUT)]
    flange = flange.faces("<Z").workplane().pushPoints(pins).hole(MR106[0] + 0.1)   # 6 mm pin holes
    link = [(LINK_BOLT_PCD / 2 * math.cos(2 * math.pi * k / 4 + math.pi / 4),
             LINK_BOLT_PCD / 2 * math.sin(2 * math.pi * k / 4 + math.pi / 4)) for k in range(4)]
    return flange.faces(">Z").workplane().pushPoints(link).hole(LINK_BOLT_D)


def front_cover():
    t = 3.0
    cover = cq.Workplane("XY").circle(HOUSING_OD / 2).circle(B6811[0] / 2 + 5.0).extrude(t)
    rim = [((HOUSING_OD / 2 - 3.5) * math.cos(2 * math.pi * k / 6 + math.pi / 6),
            (HOUSING_OD / 2 - 3.5) * math.sin(2 * math.pi * k / 6 + math.pi / 6)) for k in range(6)]
    return cover.faces(">Z").workplane().pushPoints(rim).hole(3.3)


PARTS = {"motor_mount": motor_mount, "input_shaft": input_shaft, "cycloid_disc": cycloid_disc,
         "housing": housing, "output_flange": output_flange, "front_cover": front_cover}

if __name__ == "__main__":
    shapes = {}
    for name, fn in PARTS.items():
        s = fn()
        shapes[name] = s
        cq.exporters.export(s, str(OUT / f"{name}.step"))
        cq.exporters.export(s, str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
        bb = s.val().BoundingBox()
        print(f"{name:14} {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:5.1f} mm  volume {s.val().Volume() / 1000:6.1f} cm3")
    # exploded assembly along Z for a visual check
    z = {"motor_mount": 0, "input_shaft": 12, "cycloid_disc": 30, "housing": 50, "output_flange": 90, "front_cover": 115}
    asm = cq.Assembly()
    for name, s in shapes.items():
        asm.add(s, name=name, loc=cq.Location((0, 0, z[name])))
    asm.save(str(OUT / "actuator_exploded.step"))
    for name in ("cycloid_disc", "housing", "motor_mount"):
        cq.exporters.export(shapes[name], str(OUT / f"{name}_top.svg"),
                            opt={"projectionDir": (0, 0, 1), "showHidden": False, "width": 500, "height": 500})
    ratio = N_PINS - 1
    print(f"reduction {ratio}:1; housing OD {HOUSING_OD:.1f} mm; curtate ratio R/(eN) = {PIN_CIRCLE_R / (ECC * N_PINS):.2f}")
