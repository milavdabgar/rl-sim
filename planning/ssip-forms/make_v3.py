#!/usr/bin/env python3
"""Neel's SSIP form, v3 (2026-09-29): the Desi-Lite biped instead of RobStride actuators for LeRobot.

v1 (approved) and v2 stay untouched; this writes data/neel-humanoid-v3.json from the v2 file,
keeping all personal/bank/mentor fields. Then: python3 generate.py data/neel-humanoid-v3.json --compile
Prices: live-verified 2026-09-28/29 (planning/bom-india/verified_*.tsv); element14's B-G431B-ESC1 price
is not machine-readable, so Evelta's list price (Rs 2,790.70, sold out there) is used as the estimate.
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).parent
DATE = "2026-09-29"


def inr(n):
    s = str(int(round(n)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail])


def comp(sr, name, specs, price, verified, link="", label=""):
    return {"sr": sr, "name": name, "specs": specs, "link": link, "link_label": label,
            "verified_price": verified, "verified_date": DATE, "price": inr(price)}


d = copy.deepcopy(json.loads((HERE / "data/neel-humanoid-v2.json").read_text()))
d["doc_footer_title"] = "SSIP Fund Application v3 -- Desi-Lite: Indian-Parts RL Biped (Neel)"
d["application_no"] = d["application_no"].replace(" (rev. 2)", "") + " (rev. 3)"
d["verified_date"] = DATE
d["project_title"] = "Desi-Lite: A Reinforcement-Learning Walking Biped Built Entirely from Indian-Retail Parts"
d["idea"].update({
    "problem": (
        "Humanoid robots that learn to walk in simulation and then walk on real hardware are built "
        "almost entirely from imported actuators (RobStride, CubeMars, Unitree), which for an Indian "
        "college means customs duty, import paperwork against grant money, and multi-week delays -- before "
        "anyone knows whether the team can make such a robot work. GPP RL Lab needs to prove that it can "
        "build the whole stack itself (actuators, motor-driver firmware, CAN control, and a simulation-"
        "trained walking policy) on parts it can buy locally, before committing import budgets."
    ),
    "solution": (
        "Build Desi-Lite: a 12-joint bipedal robot based on the open-source Berkeley Humanoid Lite "
        "(UC Berkeley; 3D-printed cycloidal-gearbox actuators, walking demonstrated on real hardware with "
        "an RL policy), re-engineered around parts in stock at Indian online stores. Each joint is a "
        "brushless motor, a printed 15:1 cycloidal gearbox, an AS5600 magnetic encoder and an ST "
        "B-G431B-ESC1 field-oriented-control driver on a CAN bus. Joint torque was sized in simulation "
        "first: measuring the walking policy's torque demand showed the knee and ankle-pitch joints are "
        "the torque-starved ones, so those four use the larger Pro-Range D8108 motor (~16 N·m) and the "
        "other eight use the 5010 motor. Built in two stages: a two-joint bench kit that measures real "
        "torque, backlash and latency, then the full legs on a safety gantry."
    ),
    "innovation": (
        "The design was chosen by simulation, not by guesswork. In NVIDIA Isaac Lab (4,096 robots in "
        "parallel) the D8108 variant falls in about 2% of episodes versus 4.4% for Berkeley's own "
        "reference robot and ~10% for an all-5010 build, and its gait was checked frame by frame on video "
        "(upright torso, alternating single support, 6-10 cm foot clearance, 1.1 m/s strides). The "
        "deliverable is a walking robot plus the measured actuator models that make simulation match it."
    ),
    "users": (
        "Indian engineering colleges, labs and robotics start-ups that want a learning-based legged robot "
        "without import dependence. The product is the reproducible build (Indian bill of materials with "
        "verified suppliers, printable files, firmware setup, trained policies) and training/integration "
        "support."
    ),
    "other_uses": (
        "The actuator design is reusable for arms, quadrupeds and exoskeleton joints. The robot is the lab's "
        "real-world test bed for sim-to-real research and a teaching platform. Its measured limits (joint "
        "torque, printed-gear wear, payload) form the evidence for importing higher-grade actuators for the "
        "full-size LeRobot humanoid later."
    ),
    "more_info": (
        "Revision 3 (" + DATE + "): replaces v2's plan (eight imported RobStride actuators for the LeRobot "
        "humanoid). Simulation evidence (Isaac Lab, verified by video and gait metrics): 12-joint biped "
        "walks at 0.4-1.1 m/s with 5-10 cm foot clearance; all-5010 joints fall ~10% of episodes, D8108 on "
        "knee/ankle pitch ~2%. D8108 class specification (T-Motor BE8108 100KV): 240 g, 86.8 x 26.6 mm, "
        "8 mm shaft -- the simulation already assumed +0.3 kg per upgraded joint, a conservative margin. "
        "Every part is in stock at Indian stores (Robu, Robodo, Quartz Components, element14 India, MISUMI "
        "India, Amazon.in), verified on " + DATE + ". Stage 1 is a Rs ~46.7k bench kit (two joints plus a "
        "load-cell torque rig); Stage 2 buys the remaining joints only after the bench confirms at least "
        "4.5 N·m continuous on the 5010 joint and 16 N·m on the D8108 joint. The total (Rs ~1.84 lakh) "
        "exceeds v2's Rs 1.55 lakh by about Rs 29k; proposed to cover it from the LeRobot build budget "
        "(Amir's project), which is on hold until Desi-Lite walks."
    ),
    "sketch_note": (
        "diagram: Isaac Lab training (torque-sized actuator models) -> policy -> PC/Raspberry Pi over "
        "USB-CAN -> 12 B-G431B-ESC1 drivers -> 5010 and D8108 cycloidal actuators on the Desi-Lite legs, "
        "IMU and encoders closing the loop; bench joints measure real torque/latency and feed them back"
    ),
    "prior_art": (
        "Berkeley Humanoid Lite (open source, sub-$5,000, RL walking on hardware) is the base design; we "
        "credit and build on it. What we add: an all-Indian-retail parts list with verified suppliers, "
        "simulation-driven actuator sizing (the knee/ankle upgrade), and measured actuator models for sim-"
        "to-real transfer on locally made hardware -- none of which exists for Indian builders today."
    ),
    "sketch_image": "images/neel-humanoid-v3-sketch.jpg",
    "roadmap_image": "images/roadmap-overview-v3.jpg",
})
d["idea"]["slide_summary"].update({
    "origin": "Prove the lab can build a learning-based walking robot from Indian parts before importing.",
    "how_it_works": ("Berkeley Humanoid Lite design, 12 printed cycloidal joints (D8108 on knees/ankles, "
                     "5010 elsewhere), ST FOC drivers on CAN, walking policy trained in Isaac Lab."),
    "stages": "Stage 1: two-joint bench kit + torque rig. Stage 2: full legs, walking on a safety gantry.",
    "market": "Indian colleges, labs and start-ups: reproducible build, parts list, policies, support.",
})
C = [
    comp(1, "Pro-Range D8108 100KV motor x5 (4 knee/ankle-pitch + 1 spare)", "~16 N·m through 15:1 cycloid; 240 g class, 8 mm shaft.",
         5 * 9239, "Rs 9,239 each at robu.in (in stock)", "https://robu.in/product/pro-range-d8108-100kv-cww-brushless-drone-motor/", "robu.in"),
    comp(2, "5010 360KV motor x9 (8 joints + 1 spare)", "Berkeley Humanoid Lite standard joint motor.",
         9 * 1799, "Rs 1,799 each at robu.in; Rs 1,435 at robodo.in", "https://robu.in/product/5010-360kv-high-torque-brushless-motors-multicopter-quadcopter-multi-axis-aircraft/", "robu.in"),
    comp(3, "ST B-G431B-ESC1 FOC motor driver x13 (12 + 1 spare)", "STM32G431, CAN; Recoil open-source firmware.",
         13 * 2800, "element14 India: 2,161 in stock; Rs 2,790.70 list (Evelta)", "https://in.element14.com/stmicroelectronics/b-g431b-esc1/discovery-kit-electronic-speed/dp/3247670", "element14 India"),
    comp(4, "Sensing: AS5600 encoder x13, BNO085 IMU, USB-CAN adapter", "Joint angle, body orientation, PC-to-driver bus.",
         13 * 144 + 2095 + 2189, "Rs 144 / Rs 2,095 (robocraze) / Rs 2,189 (robu)", "https://robu.in/product/magnetic-encoder-sensor-module-as5600/", "robu.in"),
    comp(5, "Gearbox bearings: MR106 x170, 6701 x24, 6811 x24", "Per Berkeley BOM: 13 MR106 + 2 x 6701 + 2 x 6811 per joint.",
         170 * 60 + 3 * 1513 + 24 * 1714.27, "Rs 60 (Quartz), Rs 1,513 per 10 (Amazon), Rs 1,714.27 (MISUMI)", "https://in.misumi-ec.com/vona2/detail/221000058301/?HissuCode=6811ZZ", "in.misumi-ec.com"),
    comp(6, "Printing: PLA+ 5 kg, M3 heat-set inserts, fastener kits", "Actuator housings/cycloids and leg structure (printed on the lab P1S).",
         5 * 750 + 36 * 43 + 3 * 252, "Rs 750/kg (Robodo), Rs 43/10 (Quartz), Rs 252/kit (Quartz)", "https://robodo.in/products/black-pla-plus-3d-printer-filament-1-75mm-3d-printing-filaments-1-kg-spool-dimensional-accuracy-0-02-mm", "robodo.in"),
    comp(7, "Power: 24V 10A SMPS x2, 6S LiPo, balance charger, e-stop, wiring", "Tethered trials first, battery after.",
         2 * 885 + 6819 + 1719 + 67 + 612 + 66, "Rs 885 (Robodo), Rs 6,819 (Robu), Rs 1,719 (Quartz)", "https://robodo.in/products/maxicom-24v-10a-switching-switch-power-supply", "robodo.in"),
    comp(8, "Safety gantry: 4040 aluminium profile x6 + T-nuts", "Overhead tether for all walking trials.",
         6 * 876 + 4 * 120, "Rs 876 (Robokits), Rs 120/10 (ThinkRobotics)", "https://robokits.co.in/mechanical-parts/aluminium-profile-accessories/astro-anodized-heavy-duty-industrial-grade-aluminium-4040-t-slot-profile", "robokits.co.in"),
    comp(9, "Bench torque rig: load cell, HX711, Arduino Nano", "Measures real joint stall torque on a lever.",
         110 + 38 + 180, "Rs 110 (Robodo), Rs 38 / Rs 180 (Quartz)", "https://quartzcomponents.com/products/hx711-load-cell-amplifier-module", "quartzcomponents.com"),
]
total = sum(int(c["price"].replace(",", "")) for c in C)
stage1 = 46668
inst = [
    {"task": "Stage 1: two-joint bench kit (1 x 5010 + 1 x D8108 joint, spares, torque rig) -- measure torque, backlash, latency",
     "amount": inr(stage1)},
    {"task": "Stage 2a: remaining joints (motors, drivers, encoders, bearings) -- only after the bench meets the torque targets",
     "amount": inr(total - stage1 - 22000)},
    {"task": "Stage 2b: power, gantry, IMU, printing; assembly and sim-to-real walking trials with documented results",
     "amount": inr(22000)},
]
d["components"] = C
d["installments"] = inst
d["total_cost_text"] = f"Rs. {inr(total)}"
d["idea"]["slide_summary"]["cost_summary"] = (
    f"Complete Desi-Lite biped from Indian stock -- Rs. {inr(total)} (v2: Rs. 1,55,000; the ~Rs 29k "
    "difference proposed from the paused LeRobot build budget)."
)
(HERE / "data/neel-humanoid-v3.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("data/neel-humanoid-v3.json total Rs", inr(total))


# ---------------------------------------------------------------------------------------------
# Amir's form v3 (2026-09-29): same LeRobot build, Rs 29,000 moved to Neel's Desi-Lite project
# (approved by Milav), and the build is sequenced after Desi-Lite walks.
# ---------------------------------------------------------------------------------------------
a = copy.deepcopy(json.loads((HERE / "data/amir-lerobot-humanoid-v2.json").read_text()))
a["doc_footer_title"] = "SSIP Fund Application v3 -- Open-Source Full-Body Humanoid (Amir Suliya)"
a["application_no"] = a["application_no"].replace(" (rev. 2)", "") + " (rev. 3)"
a["verified_date"] = DATE
a["idea"]["more_info"] = (
    "Revision 3 (" + DATE + "): scope unchanged; sequencing and budget changed. (1) The LeRobot build now "
    "starts after the companion Desi-Lite biped (Neel, v3) walks on real hardware: Desi-Lite proves the "
    "lab's actuator, CAN-control and sim-to-real stack on Indian parts first, and its measured limits are "
    "the justification for importing RobStride actuators here. Simulation review (video-verified) also "
    "showed the LeRobot walking policy needs a gait redesign before hardware, which is being done in the "
    "meantime. (2) Rs 29,000 moved to Neel's project (approved): the safety gantry is shared with "
    "Desi-Lite (its 4040 frame is sized for this robot's 15 kg), and contingency is reduced from "
    "Rs 28,500 to Rs 14,500. (3) Raspberry Pi 5 8 GB prices have risen to ~Rs 20,000 (verified "
    "2026-09-28); the reduced contingency absorbs the difference. " + a["idea"]["more_info"].split("Revision 2", 1)[0]
)
comps = a["components"]
for c in comps:
    if c["name"].startswith("Safety gantry"):
        c["name"] = "Safety gantry / overhead harness (shared with Desi-Lite)"
        c["specs"] = "Reuses the 4040 gantry funded in Neel's Desi-Lite project; no separate purchase."
        c["price"] = "0"
        c["verified_price"] = "n/a -- shared"
    if c["name"].startswith("Arm integration"):
        c["price"] = inr(int(c["price"].replace(",", "")) - 14000)
a_total = sum(int(c["price"].replace(",", "")) for c in comps)
assert a_total == 215000 - 29000, a_total
a["total_cost_text"] = f"Rs. {inr(a_total)}"
a["installments"] = [
    {"task": "After Desi-Lite walks: print and assemble the legs structure; torso and ankle actuators, Pi 5, bearings/fasteners",
     "amount": inr(115000)},
    {"task": "Power system, spare actuator, SO-101 arm integration, full-body demo and build guide",
     "amount": inr(a_total - 115000)},
]
a["idea"]["slide_summary"]["cost_summary"] = (
    f"LeRobot legs + SO-101 arm integration -- Rs. {inr(a_total)} (v2: Rs 2,15,000; Rs 29,000 moved to "
    "the Desi-Lite biped, gantry shared)."
)
a["idea"]["slide_summary"]["stages"] = ("Stage 0: wait for Desi-Lite to walk (proves the stack). Stage 1: legs, "
                                        "power. Stage 2: arm integration and full-body demo.")
(HERE / "data/amir-lerobot-humanoid-v3.json").write_text(json.dumps(a, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("data/amir-lerobot-humanoid-v3.json total Rs", inr(a_total))
