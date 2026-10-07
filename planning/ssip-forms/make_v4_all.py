#!/usr/bin/env python3
"""Consolidated SSIP forms v4 (2026-10-07): all four projects, components built from the FINAL BOM.

One humanoid (Desi-Lite, 22 joints) split by budget: Amir = lower body, Neel = upper body; Darshan = 5" H7 research
quads for sim-to-real control + the lab's camera tracking / human motion-capture system; testbeds = v2 scope +
ST STEVAL-EDUKIT01 reference pendulum. Every component line is a section of planning/bom-india/BOM_final_<date>.csv
(live-verified links), so form totals equal the BOM totals. Earlier versions (v1 approved, v2, v3, the LeRobot plan)
are kept unchanged. Writes data/<name>-v4.json; then: python3 generate.py data/<name>-v4.json --compile
"""
import collections
import copy
import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
DATE = "2026-10-07"
BOM = HERE.parent / "bom-india" / f"BOM_final_{DATE}.csv"
PROJ = {"Foundational": "testbeds", "Sim-to-Real RL Flight": "drone", "Desi-Lite Humanoid: Lower": "lower",
        "Desi-Lite Humanoid: Upper": "upper"}


def inr(n):
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    h, t = s[:-3], s[-3:]
    p = []
    while len(h) > 2:
        p.insert(0, h[-2:]); h = h[:-2]
    return ",".join(([h] if h else []) + p + [t])


def store_of(url):
    return url.split("/")[2].replace("www.", "") if url.startswith("http") else ""


rows = collections.defaultdict(lambda: collections.OrderedDict())
for r in csv.DictReader(open(BOM)):
    key = next(v for k, v in PROJ.items() if r["Project"].startswith(k))
    rows[key].setdefault(r["Section"], []).append(r)


def components(key):
    out = []
    for i, (sect, rs) in enumerate(rows[key].items(), 1):
        total = sum(int(r["Est. cost (Rs)"] or 0) for r in rs)
        main = max(rs, key=lambda r: int(r["Est. cost (Rs)"] or 0))
        items = "; ".join(f"{r['Item']} x{r['Qty needed']}" for r in rs)
        stores = sorted({r["Option 1 store"] for r in rs if r["Option 1 store"] and r["Option 1 store"] not in ("various", "estimate")})
        out.append({"sr": i, "name": f"{sect}: {items}", "specs": f"{len(rs)} BOM line(s); stores: {', '.join(stores) or '--'}",
                    "link": main["Option 1 link"], "link_label": store_of(main["Option 1 link"]),
                    "verified_price": "itemised in the final BOM", "verified_date": DATE,
                    "price": inr(total)})
    return out, sum(int(c["price"].replace(",", "")) for c in out)


def finish(d, key, title, footer, inst_first, inst_first_task, inst_rest_task, cost_summary):
    comps, tot = components(key)
    d["doc_footer_title"] = footer
    d["application_no"] = d["application_no"].split(" (rev.")[0] + " (rev. 4)"
    d["verified_date"] = DATE
    d["project_title"] = title
    d["components"] = comps
    d["total_cost_text"] = f"Rs. {inr(tot)}"
    d["installments"] = [{"task": inst_first_task, "amount": inr(inst_first)},
                         {"task": inst_rest_task, "amount": inr(tot - inst_first)}]
    d["idea"]["slide_summary"]["cost_summary"] = cost_summary.format(total=inr(tot))
    return d, tot


SIM_FULL = ("the complete 22-joint robot was trained in NVIDIA Isaac Lab and checked frame by frame on video: it walks "
            "(2.7-2.8% falls, 15-17 cm stance on 3 seeds), runs at 1.0-1.2 m/s with a real flight phase, carries +4 kg, "
            "crouches by command, and reaches with its right hand (hand inside the target area 98.5-99.8% of the time); "
            "Berkeley's original 6 N·m design fell in 33% of episodes under the same training, Desi-Lite in 2-4%")

# ---------------- Amir: lower body ----------------
a = json.loads((HERE / "data/amir-desi-lower-v4.json").read_text())
a["idea"]["more_info"] = a["idea"]["more_info"].replace(
    "the complete 22-joint robot (these legs plus the two 5-joint arms) was also trained in Isaac Lab to walk with its arms on",
    SIM_FULL)
a, ta = finish(a, "lower", a["project_title"], "SSIP Fund Application v4 -- Desi-Lite Humanoid: Lower Body (Amir Suliya)",
               46826, "Stage 1: two-joint bench kit (1 x 5010 + 1 x D8108 joint, spares, torque rig) -- measure torque, backlash, latency",
               "Stage 2: remaining leg joints, bearings, power, gantry, printing, spares -- after the bench meets the torque targets; walking trials",
               "Desi-Lite lower body (12 joints, power, gantry, bench rig) -- Rs. {total} of Rs 2,15,000 approved.")

# ---------------- Neel: upper body ----------------
n = json.loads((HERE / "data/neel-desi-upper-v4.json").read_text())
for k in ("more_info", "innovation"):
    n["idea"][k] = n["idea"][k].replace(
        "the complete 22-joint robot (these legs plus the two 5-joint arms) was also trained in Isaac Lab to walk with its arms on",
        SIM_FULL)
if "crouch + reach" not in n["idea"]["more_info"]:
    n["idea"]["more_info"] += (" Arm reaching is already learned in simulation on the full robot (about 4 cm hand error while "
                           "walking slowly, 3-4% falls); crouch + reach for pick-and-place is training now.")
n, tn = finish(n, "upper", n["project_title"], "SSIP Fund Application v4 -- Desi-Lite Humanoid: Upper Body (Neel)",
               80000, "Stage 1: torso frame, Raspberry Pi 5, CAN buses, power distribution, one arm (5 joints) on the bench",
               "Stage 2: second arm, grippers, spares; full-body integration with the legs and demo",
               "Desi-Lite upper body (10 arm joints, torso, Pi 5, grippers) -- Rs. {total} of Rs 1,55,000.")

# ---------------- Testbeds ----------------
t = json.loads((HERE / "data/mali-control-fundamentals-v2.json").read_text())
t["idea"]["more_info"] = (
    "Revision 4 (" + DATE + "): scope unchanged; one addition and updated sources. (1) Added an ST STEVAL-EDUKIT01 rotary "
    "inverted pendulum kit (element14 India) as a known-good reference rig: the lab validates the latency-robust policy on it "
    "first, then on the two DIY rigs built from the parts below. (2) The companion humanoid is now the Desi-Lite humanoid "
    "(Amir lower body, Neel upper body); the P1S prints its actuator housings and links (all parts fit the 256 mm bed). "
    "(3) The SO-101 arm pair is now the lab's main manipulation platform. All lines re-verified live on " + DATE + ". "
    + t["idea"]["more_info"].split("Revision 2", 1)[0])
t, tt = finish(t, "testbeds", t["project_title"], "SSIP Fund Application v4 -- Foundational Sim-to-Real Control Testbeds",
               80000, "3D printer + EDUKIT01 reference pendulum + DIY pendulum and cart-pole rigs; validate the sim-to-real control pipeline",
               "SO-101 arm pair, consumables, integration testing and documentation",
               "Pendulum (ST EDUKIT01 + DIY), cart-pole, SO-101 arms, P1S printer -- Rs. {total} of Rs 1,16,000.")

# ---------------- Darshan: drone + lab motion capture ----------------
dr = json.loads((HERE / "data/darshan-drone-v2.json").read_text())
dr["idea"].update({
    "problem": (
        "Learned (reinforcement-learning) flight controllers usually fail on real drones because the real control loop has "
        "delay and motor dynamics the simulator does not model. GPP RL Lab's strongest simulation result is a latency-robust "
        "training recipe that closed this delay gap for a simulated quadcopter; it now needs a real aircraft whose motors and "
        "delay can be measured. Separately, the lab's humanoid needs real human motion data to learn natural movement, and "
        "every project needs ground-truth position tracking -- which the lab does not have."),
    "solution": (
        "Build two identical 5-inch research quadcopters from parts sold in India: Holybro Kakute H7 flight controller "
        "(runs PX4, ArduPilot and Betaflight, so the lab can run its own controllers), a 32-bit 4-in-1 ESC with per-motor RPM "
        "telemetry, T-Motor 2306 6S motors, ExpressLRS radio and a Raspberry Pi Zero 2 W companion computer. A thrust test "
        "stand plus the RPM telemetry give the real motor model, from which the simulator twin of THIS drone is built; the "
        "RL controller is then trained for disturbance rejection and trajectory tracking under the measured delay and "
        "compared with PX4's own controller. Three 120 fps global-shutter cameras with AprilTags give ground-truth "
        "position for the drones and double as the lab's multi-view human motion-capture system, recording demonstrations "
        "that are retargeted to the Desi-Lite humanoid."),
    "innovation": (
        "The drone is the lab's fast real-robot testbed for its central research claim (latency-robust sim-to-real transfer "
        "across very different robots): the loop from simulation to flight to measurement takes days, and a crash costs "
        "hundreds of rupees. The same camera system serves all four projects (drone tracking, humanoid imitation data, "
        "SO-101 object poses, pendulum ground truth), replacing separate per-project sensors."),
    "users": (
        "Indian colleges and labs that want an affordable, measured research quadcopter with a matched simulator and trained "
        "policies (teaching and research kit); robotics and animation teams that need low-cost multi-view motion capture."),
    "other_uses": (
        "The thrust/latency stand is shared with the humanoid's torque rig; the camera system is the lab's general tracking "
        "and motion-capture tool; the second drone enables payload/wind robustness and, later, drone + humanoid coordination."),
    "more_info": (
        "Revision 4 (" + DATE + "): hardware re-selected for research quality from parts verified in stock at Indian stores "
        "(RC Mumbai, IoTCart, Robu, element14 India, Amazon.in). Rejected: F450 + Pixhawk 2.4.8 clone + A2212 (slow motors, "
        "no RPM feedback, unmeasured delay) and a 690 mm perception hexacopter (~Rs 3.1 lakh for one aircraft, unsafe "
        "indoors). A 3.5-inch ducted build would be safer but its PX4-capable parts were not in Indian stock; prop guards are "
        "printed on the lab P1S instead. v1's goal (motion data for humanoid imitation learning) is kept, using fixed cameras "
        "instead of drone-borne ones. Flights on campus are research flights by a government educational institution in a "
        "green zone, exempt from type certificate, UIN and remote pilot certificate under the Drone Rules 2021 (zone to be "
        "checked on the DGCA airspace map before flying)."),
    "sketch_note": (
        "diagram: thrust stand + ESC RPM telemetry -> measured motor/delay model -> simulator twin -> RL training with latency "
        "and physics randomization -> policy on Pi Zero 2 W -> Kakute H7 (PX4) -> 5\" quad; overhead global-shutter cameras "
        "track the drones and record human demonstrations for the humanoid"),
    "prior_art": (
        "RL flight control and sim-to-real transfer for quadcopters are active research areas (e.g. RL policies flown on "
        "Crazyflies), and markerless multi-view motion capture is established. The contribution is a real-flight test of "
        "the lab's specific latency-robustness method on a measured, Indian-sourced research quad, and a shared low-cost "
        "tracking/motion-capture system feeding the lab's humanoid."),
    "sketch_image": "images/darshan-drone-v4-sketch.jpg",
    "roadmap_image": "images/roadmap-overview-v4.jpg",
})
dr["idea"]["slide_summary"].update({
    "origin": "Real-hardware test of the lab's latency-robust control recipe, plus a camera system serving all four projects.",
    "how_it_works": "5\" Kakute H7 quads with RPM telemetry; simulator twin from thrust-stand data; RL vs PX4 under measured delay; overhead cameras for tracking and human motion capture.",
    "stages": "Stage 1: one drone, thrust stand, cameras -- measure, build the twin, first RL flights. Stage 2: second drone, payload/wind robustness.",
    "market": "Indian colleges/labs: measured research quad + simulator + policies; low-cost motion capture.",
})
dr, td = finish(dr, "drone", "Sim-to-Real RL Flight Control on Measured Research Quadcopters, with Lab Motion Capture",
                "SSIP Fund Application v4 -- RL Flight Control + Lab Motion Capture (Darshan)",
                65000, "Stage 1: first quad, thrust/latency stand, cameras, radio, charger, batteries -- measure, build the simulator twin, first RL flights",
                "Stage 2: second quad, spares, safety net -- payload / wind robustness and repeatability",
                "Two 5\" H7 research quads + lab camera tracking/motion capture -- Rs. {total} of Rs 1,10,000.")

for name, d in (("amir-desi-lower-v4", a), ("neel-desi-upper-v4", n), ("mali-control-fundamentals-v4", t), ("darshan-drone-v4", dr)):
    (HERE / f"data/{name}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
for name, tot, bud in (("testbeds", tt, 116000), ("drone", td, 110000), ("lower", ta, 215000), ("upper", tn, 155000)):
    print(f"{name:9} Rs {inr(tot):>9} / {inr(bud):>9}")
print("total", inr(tt + td + ta + tn))
