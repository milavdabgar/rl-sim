"""Step-by-step buying guide for the four SSIP grants (2026-11-06). Reads the per-project BOM (BOM_final_2026-10-30.csv,
left unchanged) and applies the cross-team plan: the actuator bench under the testbeds grant, spares that the projects
really use, and about 10% of each grant kept for price changes and failures.

  python3 build_buying_guide.py      # writes BUYING_GUIDE.md (+ pandoc -> BUYING_GUIDE.pdf)
"""
import csv

GRANT = {"B": 116000, "D": 210500, "A": 215000, "N": 155300}
NAME = {"B": "Bhavin: control testbeds", "D": "Darshan: motion capture and multi-robot platform",
        "A": "Amir: humanoid legs", "N": "Neel: humanoid upper body"}
PROJ = {"Founda": "B", "Motion": "D", "Open-S": "A", "Sim-to": "N"}
inr = lambda x: f"{x:,.0f}" if x < 1e5 else f"{int(x) // 100000},{int(x) % 100000:05,d}".replace(",0", ",0")


def rs(x):
    x = round(x)
    s = str(abs(x))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        s = head + "," + tail
    return ("-" if x < 0 else "") + "Rs " + s


rows = [r for r in csv.DictReader(open("BOM_final_2026-10-30.csv")) if r["Status"] != "CONTINGENCY"]
STEP_OF = {  # BOM section -> step
    ("B", "Stage 1: rotary pendulum"): 1, ("B", "Shared consumables"): 1, ("B", "Stage 2: cart-pole"): 2,
    ("B", "Stage 3: SO-101 arm pair"): 2,
    ("D", "Test stand"): 2, ("D", "Safety"): 2, ("D", "Flight control"): 2, ("D", "Propulsion"): 2, ("D", "Airframe"): 2,
    ("D", "Power"): 2, ("D", "Radio"): 2, ("D", "Companion"): 2, ("D", "Tracking / motion capture"): 2,
    ("A", "Bench torque rig"): 1, ("A", "Printing & fasteners"): 1,
}
D8108, DRV, ENC, CAN = 9239.0, 4394.40, 135.91, 2086.0
BRG_D8108, BRG_5010 = 4700.0, 2500.0          # bearings per joint, estimated from the BOM's bearing lines
LINES = []                                     # (team, step, what, amount, note)
for r in rows:
    t = PROJ[r["Project"][:6]]
    item, cost = r["Item"], float(r["Est. cost (Rs)"])
    step = STEP_OF.get((t, r["Section"]), 4)
    if t == "A" and item.startswith("Pro-Range D8108"):   # 2 of the 5 come with the bench kit (testbeds grant)
        LINES.append((t, 4, "Pro-Range D8108 100KV motor: 2 knee/ankle pitch + 1 spare (the bench brings the other 2)",
                      cost - 2 * D8108, r["L1 store"]))
        continue
    if t == "A" and r["Section"] == "Gearbox bearings" and any(k in item for k in ("6811", "MR106", "6701")):
        cost -= 2 * BRG_D8108 * cost / sum(float(x["Est. cost (Rs)"]) for x in rows if PROJ[x["Project"][:6]] == "A"
                                            and any(k in x["Item"] for k in ("6811", "MR106", "6701")))
        item += " (less the 2 bench joints)"
    if t == "A" and "24V 10A" in item:
        LINES.append((t, 1, "24V 10A 240W SMPS x1 (bench power)", cost / 2, r["L1 store"]))
        LINES.append((t, 4, "24V 10A 240W SMPS x1 (second, tethered trials)", cost / 2, r["L1 store"]))
        continue
    if t == "N" and r["Section"] == "Compute & bus":
        step = 3
    LINES.append((t, step, f"{item} x{r['Qty needed']}", cost, r["L1 store"]))

ADD = [
    ("B", 1, "Actuator bench: 2 D8108 joint kits (motor, B-G431B driver, AS5600, bearing set); the 2 joints later go on the "
             "legs", 2 * (D8108 + DRV + ENC + BRG_D8108), "Robu / element14 / bearings as in Amir's BOM"),
    ("B", 1, "USB-CAN adapter for the bench", CAN, "Robu"),
    ("B", 5, "2 spare STS3215 C018 12 V servos (SO-101 follower)", 2 * 2419, "Evelta"),
    ("A", 5, "Second 6S 5200 mAh robot LiPo (trials without waiting for a charge)", 6819, "Robu"),
    ("A", 5, "2 spare 5010 360KV motors", 2 * 1435, "Robodo"),
    ("A", 5, "Spare bearing sets: 1 D8108 joint + 1 5010 joint", BRG_D8108 + BRG_5010, "as in the BOM"),
    ("A", 4, "Gate A decision: bearings for 2 D8108 hip-pitch joints if the bench shows the 5010 is short; else 2 more "
             "spare joint bearing sets", 2 * BRG_D8108, "as in the BOM"),
    ("N", 5, "Spare B-G431B-ESC1 driver for the arm bus", DRV, "element14 India"),
    ("D", 1, "3D printing, batch 1: fit-test coupons (bearing seats, insert holes, pendulum tip pocket)", 3000,
     "alumni / vendor"),
    ("D", 2, "3D printing, batch 2: pendulum, cart-pole, drone guards and mounts (~1 kg)", 7000, "alumni / vendor"),
    ("D", 4, "3D printing, batch 3: humanoid gearboxes and links (~4 kg + ~2 kg re-prints)", 35000, "alumni / vendor"),
    ("D", 5, "Spare Kakute H7 flight controller", 22206 / 2, "IoTCart"),
    ("D", 5, "Spare AIKON 35A 4-in-1 ESC", 9688 / 2, "RC Mumbai"),
    ("D", 5, "2 more 6S 1300 mAh LiPos (4 flights a session -> 6)", 2 * 13698 / 4, "Anubis RC"),
    ("D", 5, "6 more prop sets", 1344, "RC Mumbai"),
    ("D", 4, "Gate A decision: 2 D8108 motors for the humanoid's hip pitch (if the bench shows the 5010 is short), "
             "else 2 spare D8108s for the 6 D8108 joints", 2 * D8108, "Robu"),
]
LINES += ADD
STEPS = {
    1: ("Step 1 (week 1): the cheap first proofs",
        "Pendulum rig, the two-joint actuator bench and its power, first fit-test prints. These decide the rest: the "
        "pendulum proves the sim-to-real path, the bench measures the humanoid's real torque, heat and backlash."),
    2: ("Step 2 (weeks 1-2): drone, motion capture, cart-pole, SO-101",
        "Low-risk, well-understood parts. The drone can fly by hand while the cameras are calibrated."),
    3: ("Step 3 (week 2): humanoid computer and CAN",
        "The Pi 5 and USB-CAN run the bench joints first, so the runtime is tested before the rest of the robot."),
    4: ("Step 4 (after Gate A, ~week 3-5): the humanoid",
        "Gate A = the bench joints reach the policy's 5 N.m at 20 A without overheating. If yes, buy the legs and arms "
        "as listed. If not, the two Gate A lines turn into D8108 hip-pitch joints."),
    5: ("Step 5 (after the first trials): spares that the trials show are needed",
        "Bought once the first runs show what breaks. Each line is a part the project uses, not a tool."),
}

md = ["# Buying guide: four SSIP grants, step by step", "",
      "GP Palanpur RL Lab, 2026-11-06. Built from the per-project BOM (`BOM_final_2026-10-30.csv`, unchanged; prices "
      "and stock from the 30 Oct check: re-check on the order day). Rule: each team spends only its own grant; a team "
      "may buy parts that another SSIP project uses. About 10% of each grant is kept for price changes and failures.",
      "", "## Summary", "", "| Team | Grant | Planned purchases | Kept (price changes, failures) |", "|------------------------|--------|--------------|--------------|"]
for t in "BDAN":
    s = sum(l[3] for l in LINES if l[0] == t)
    md.append(f"| {NAME[t]} | {rs(GRANT[t])} | {rs(s)} ({100 * s / GRANT[t]:.0f}%) | {rs(GRANT[t] - s)} "
              f"({100 * (GRANT[t] - s) / GRANT[t]:.0f}%) |")
tot = sum(l[3] for l in LINES)
md += [f"| **All four** | **{rs(sum(GRANT.values()))}** | **{rs(tot)}** | **{rs(sum(GRANT.values()) - tot)}** |", "",
       "## Before ordering", "",
       "1. Printing: ask the alumni which printers he has and quote per batch (filament + machine time). Any Bambu Lab "
       "with a 256 mm bed (A1, P1S, P2S, X1C, H2 series) prints every part; the A1 mini (180 mm) is too small for the "
       "largest humanoid parts (~200 mm). An enclosed one (P1S, P2S, X1C, H2) is better for PETG gearbox parts.",
       "2. Re-run the live price/stock check for the step's lines (element14 drivers and Robu D8108s move most).",
       "3. One shared ledger: date, team grant, item, amount, which project uses it.", ""]
for k, (title, why) in STEPS.items():
    md += [f"## {title}", "", why, "", "| Grant | Item | Amount | Store (L1) |", "|--|------------------------------------------|---------|--------------|"]
    for t in "BDAN":
        for l in LINES:
            if l[0] == t and l[1] == k:
                md.append(f"| {t} | {l[2]} | {rs(l[3])} | {l[4]} |")
    md.append(f"| | **Step total** | **{rs(sum(l[3] for l in LINES if l[1] == k))}** | |")
    md.append("")
md += ["## Per grant", ""]
for t in "BDAN":
    md += [f"### {NAME[t]}: {rs(GRANT[t])}", "", "| Step | Planned |", "|---|---|"]
    for k in STEPS:
        s = sum(l[3] for l in LINES if l[0] == t and l[1] == k)
        if s:
            md.append(f"| {k} | {rs(s)} |")
    s = sum(l[3] for l in LINES if l[0] == t)
    md += [f"| kept | {rs(GRANT[t] - s)} |", ""]
md += ["Key: B = Bhavin, D = Darshan, A = Amir, N = Neel. Bearing sets per joint are estimates from the BOM's bearing "
       "lines (D8108 joint ~Rs 4,700, 5010 joint ~Rs 2,500). Printing amounts are estimates until the alumni quotes.", ""]
open("BUYING_GUIDE.md", "w").write("\n".join(md))
for t in "BDAN":
    s = sum(l[3] for l in LINES if l[0] == t)
    print(t, rs(s), "of", rs(GRANT[t]), f"kept {100 * (GRANT[t] - s) / GRANT[t]:.1f}%")
