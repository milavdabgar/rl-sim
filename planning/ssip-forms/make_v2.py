#!/usr/bin/env python3
"""Build the v2 (revised-scope) SSIP data files from the approved v1 files.

v1 (data/<project>.json and the matching .tex/.pdf) is what was submitted and approved; it is
never modified. This script copies each v1 file, keeps all personal/bank/mentor fields exactly,
and replaces the technical scope, budget and sketches -> data/<project>-v2.json. Then run
    python3 generate.py data/<project>-v2.json --compile
Rationale for every change: REVISION-v2.md.

Price basis (2026-09-27): RobStride actuators are USD list prices from retailers, converted as a
landed estimate of Rs. 118 per USD (Rs. 88/USD x ~1.28 for customs duty + IGST, + ~5% shipping).
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
DATE = "2026-09-27"
LANDED = 118  # Rs. per USD, see docstring


def usd(n_units, unit_usd):
    return round(n_units * unit_usd * LANDED, -2)


def inr(n):
    """Indian digit grouping: 155000 -> '1,55,000'."""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def comp(sr, name, specs, price, verified_price, link="", link_label="", date=DATE):
    return {
        "sr": sr, "name": name, "specs": specs, "link": link, "link_label": link_label,
        "verified_price": verified_price, "verified_date": date, "price": inr(price),
    }


def finish(d, components, installments):
    total = sum(int(c["price"].replace(",", "")) for c in components)
    inst_total = sum(int(i["amount"].replace(",", "")) for i in installments)
    assert total == inst_total, (d["project_title"], total, inst_total)
    d["components"] = components
    d["installments"] = installments
    d["total_cost_text"] = f"Rs. {inr(total)}"
    return total


def revise(name, footer, app_suffix=" (rev. 2)"):
    d = copy.deepcopy(json.loads((DATA / f"{name}.json").read_text()))
    d["doc_footer_title"] = footer
    d["application_no"] = d.get("application_no", "") + app_suffix
    d["verified_date"] = DATE
    return d


ROADMAP = "images/roadmap-overview-v2.jpg"
SAVINGS_NOTE = (
    "Across the four revised projects the combined budget falls from Rs. 6,96,800 (v1) to "
    "Rs. 5,96,000 (v2); the Rs. 1,00,800 released comes almost entirely from the re-scoped drone project."
)

# ----------------------------------------------------------------------------------------------
# 1. Foundational testbeds (pendulum, cart-pole, SO-101): scope kept, framing and printer fixed.
# ----------------------------------------------------------------------------------------------
mali = revise("mali-control-fundamentals",
              "SSIP Fund Application v2 -- Foundational Sim-to-Real Control Testbeds")
mali["idea"].update({
    "problem": (
        "GPP RL Lab's goal this SSIP cycle is a sim-to-real reinforcement-learning pipeline good "
        "enough to build products on: policies trained purely in simulation (with physics domain "
        "randomization and robustness to control delay) that then run on real hardware. In simulation "
        "the lab has already shown the key ingredient -- a latency-robust control recipe (a learned "
        "world-model belief state + physics randomization + curriculum warm-starting) that kept a "
        "rotary pendulum performing under realistic 10-20 ms control delay where every simpler fix "
        "scored near zero, and that transferred to a simulated quadcopter. None of this has been "
        "proven on real hardware yet. Betting the larger builds this cycle (the open LeRobot humanoid "
        "and the RL-controlled drones) on an untested pipeline would be a bad R&D bet."
    ),
    "solution": (
        "Build three classical testbeds -- a rotary inverted pendulum, a cart-pole rig, and a "
        "standalone SO-101 robotic-arm pair -- and use them to prove the pipeline end to end: "
        "measure each rig's real latency and physics, set the simulation's randomization ranges from "
        "those measurements, train in simulation, and deploy through a real-time control bridge. The "
        "pendulum comes first because it is the exact system the latency-robust recipe was developed "
        "on in simulation, so it is the cleanest possible real-world test of the lab's main research "
        "result. The cart-pole checks the pipeline generalizes to a second dynamics model, and the "
        "SO-101 pair (validated here on reach and pick-place) is handed over as working hardware to "
        "become the arms of the companion open-humanoid project. Once working, the validated pipeline "
        "is packaged as a fixed-fee integration engagement for small robotics teams."
    ),
    "innovation": (
        "Most student control projects stop at a simulation demo or a hand-tuned PID loop. Here the "
        "deliverable is a measured, repeatable sim-to-real transfer -- with the real rig's delay and "
        "physics fed back into the simulator -- on three different control problems, including the "
        "first real-hardware test of a latency-robustness method the lab developed and verified in "
        "simulation. That is what the first due-diligence pass on a technology looks like: not 'did it "
        "work once' but 'does it transfer reliably enough to stake bigger builds on it'."
    ),
    "users": (
        "Small robotics manufacturers, automation startups and engineering colleges that need "
        "RL-trained controllers on real hardware but cannot build a domain-randomization and "
        "sim-to-real deployment pipeline in-house, and cannot access the tooling built for well-funded "
        "labs. The product is the validated, documented pipeline itself -- including the step that "
        "measures a customer's real system and tunes the simulator to it -- offered as licensing or "
        "integration engagements."
    ),
    "other_uses": (
        "The same pipeline, and the measure-then-randomize method, is reused directly by the two "
        "companion projects: the SO-101 arm pair built here becomes the open humanoid's arms, and the "
        "latency-robust recipe proven on the pendulum is the same one the drone project deploys in "
        "flight. The testbeds also remain as teaching rigs for the lab's RL course material."
    ),
    "more_info": (
        "Revision 2 (" + DATE + "): scope and budget unchanged from the approved v1; two corrections. "
        "(1) The v1 form said the P1S would print the LeRobot humanoid's structure. Its 256 mm bed is "
        "too small for the largest parts (the thigh halves are 391 mm long), so the P1S prints the "
        "SO-101 frames and the humanoid's smaller parts, and the few oversize parts are printed by a "
        "service (budgeted in the humanoid project). (2) The companion humanoid is now the open "
        "LeRobot humanoid rather than a Hiwonder AiNex (see that project's v2). Stage 1 (pendulum): "
        "Arduino-class microcontroller, stepper, AS5600 magnetic encoder -- the control loop plus a "
        "measured end-to-end delay. Stage 2 (cart-pole): linear rail, cart, motor, encoder. Stage 3 "
        "(arm): SO-101 leader+follower pair, validated standalone, then handed over. Ship criterion: "
        "repeatable sim-to-real transfer on all three rigs, not just a good simulation reward curve."
    ),
    "sketch_note": (
        "diagram: rotary inverted pendulum (Stage 1) -> cart-pole rig (Stage 2) -> SO-101 arm pair "
        "(Stage 3), one common measure-randomize-train-deploy pipeline validated at each stage, arm "
        "pair handed off to the open LeRobot humanoid project"
    ),
    "roadmap_image": ROADMAP,
})
mali["idea"]["slide_summary"].update({
    "origin": ("The lab's latency-robust control recipe works in simulation; this project is its "
               "first real-hardware test, cheaply, before the bigger builds depend on it."),
    "how_it_works": ("Measure each rig, randomize the simulator around the measurements, train, "
                     "deploy via a real-time control bridge on a pendulum, a cart-pole and an SO-101 "
                     "arm; the arm is handed to the humanoid project."),
    "stages": ("Stage 1: pendulum (latency-robust recipe on real hardware). Stage 2: cart-pole. "
               "Stage 3: SO-101 arm pair, handed over as working hardware."),
})
c = mali["components"]
c[1]["specs"] = c[1]["specs"].replace("Reference design: github.com/ferrolho/rotary-inverted-pendulum.",
                                      "Reference design: ferrolho/rotary-inverted-pendulum on GitHub.")
c[0]["specs"] = ("3D printer -- prints the SO-101 frames and the smaller LeRobot humanoid parts; "
                 "parts longer than its 256 mm bed are printed by a service (humanoid budget).")
mali_total = finish(mali, c, mali["installments"])

# ----------------------------------------------------------------------------------------------
# 2. Amir: open LeRobot humanoid -- mechanical/electrical build + SO-101 arm integration.
#    Corrected actuators (RobStride, per the official BOM) and costing; shares the legs'
#    actuator set with Neel's project.
# ----------------------------------------------------------------------------------------------
amir = revise("amir-lerobot-humanoid",
              "SSIP Fund Application v2 -- Open-Source Full-Body Humanoid (Amir Suliya)")
amir["idea"].update({
    "problem": (
        "Commercial full-body humanoids start around $6,000 (Unitree) and are closed units a lab "
        "cannot open, repair or modify. Hugging Face's LeRobot humanoid is an open, 3D-printed "
        "alternative, but it is an early experimental platform: its legs exist as a documented design, "
        "not as a working, integrated robot with arms, and building one needs real mechanical, "
        "electrical and integration work. GPP RL Lab has already trained this exact robot to walk in "
        "simulation (NVIDIA Isaac Lab, 8,192 parallel robots: stable walking at 0.8 m/s and running at "
        "up to 1.3 m/s), so the missing piece is the physical robot."
    ),
    "solution": (
        "Build the LeRobot humanoid from the official open hardware release (the huggingface/lerobot-humanoid-"
        "hardware repository on GitHub): 3D-printed structure, 12 RobStride quasi-direct-drive actuators on "
        "a CAN-FD bus, Raspberry Pi 5 and IMU. Then mount the SO-101 arm pair built by the companion "
        "testbeds project at the shoulders, with one control stack for legs and arms. This project "
        "owns the robot as hardware: printing and assembly, the torso and ankle actuators, power "
        "system, safety gantry, and arm integration. The companion 'RL Locomotion on the LeRobot "
        "Humanoid' project (v2 of the former AiNex proposal) funds the eight high-torque leg actuators "
        "and owns the walking controller -- one robot, two clearly split halves of the work."
    ),
    "innovation": (
        "The LeRobot humanoid's creators describe it as an early platform with early standing and "
        "walking results. Building it, integrating a proven open arm onto it, and releasing the "
        "mechanical adapters, wiring and build guide is systems-integration work with no published "
        "precedent we found. Pairing that build with a walking policy already trained on the same "
        "robot in simulation means the robot is designed to be controlled by learning from day one, "
        "not by hand-scripted motions."
    ),
    "users": (
        "Research labs, engineering colleges and maker teams that want a full-body (legs plus arms) "
        "humanoid they can open, repair and modify, at a fraction of commercial pricing. The product "
        "is the kit, the reference build and the integration service -- sold or licensed to teams "
        "building their own units."
    ),
    "other_uses": (
        "The robot is the shared real-world platform for the lab's humanoid research (walking, "
        "bending, pick-and-place already trained in simulation) and a teaching platform for "
        "students. The arm-mounting and wiring recipe is reusable for other open arm and leg designs."
    ),
    "more_info": (
        "Revision 2 (" + DATE + "): v1 described the legs as 'Feetech actuators, ~$2,500 in parts'. "
        "The official BOM actually uses 12 RobStride quasi-direct-drive actuators (2x 00, 2x 02, "
        "4x 03, 4x 05) at 48 V on CAN-FD. At retailer list prices ($125 / $145 / $225 / $110) "
        "these alone cost about $1,880, roughly Rs. 2.2 lakh landed -- more than v1's whole "
        "legs budget. The fix is to split the robot between two projects: this one buys the four "
        "torso and ankle-linkage actuators (00, 05) plus a spare 03 (the most "
        "fall-exposed joint), and the companion RL-locomotion project buys the eight hip and knee "
        "actuators (02, 03) and the CAN-FD adapter and IMU. Printing: about 3.8 kg of PLA+ "
        "(estimated from the official STL files); parts longer than the P1S's 256 mm bed (the "
        "391 mm thigh halves) go to a print service. First walking trials are tethered to a "
        "48 V bench supply under an overhead safety gantry; the battery pack comes after. "
        "Deliverable: a working full-body humanoid, a build guide, and the integration files."
    ),
    "sketch_note": (
        "diagram: LeRobot humanoid legs (3D-printed, 12 RobStride actuators on CAN-FD) + SO-101 arm "
        "pair from the testbeds project mounted at the shoulders, one control stack for legs and arms"
    ),
    "prior_art": (
        "The SO-101 arm and the LeRobot humanoid legs each exist as separate open-source designs; "
        "commercial full humanoids exist at a much higher price as closed units. We do not claim to "
        "invent either component. The contribution is building, integrating and documenting the two "
        "as one reproducible full-body humanoid, controlled by a policy trained in simulation for "
        "this exact robot."
    ),
    "roadmap_image": ROADMAP,
})
amir["idea"]["slide_summary"].update({
    "origin": ("The lab already trained the LeRobot humanoid to walk and run in simulation; the "
               "missing piece is a real, integrated robot."),
    "how_it_works": ("Build the open LeRobot legs (12 RobStride actuators, CAN-FD, Pi 5), mount the "
                     "SO-101 arm pair, one control stack; the walking controller comes from the "
                     "companion RL-locomotion project."),
    "stages": ("Stage 1: print, assemble, power and safety gantry. Stage 2: arm integration and a "
               "full-body demo."),
    "market": ("Labs, colleges and maker teams wanting an open, repairable full-body humanoid far "
               "below Unitree-class pricing; sold as kits, reference builds or integration service."),
})
RS00 = ("https://aifitlab.com/products/robstride-00-motor", "aifitlab.com")
RS02 = ("https://robotopian.com/products/robstride-02-qdd-actuator", "robotopian.com")
RS03 = ("https://www.seeedstudio.com/Robostride-03-Actuator-p-6774.html", "seeedstudio.com")
RS05 = ("https://www.roboticscenter.ai/store/product/robstride-05", "roboticscenter.ai")
amir_c = [
    comp(1, "RobStride 00 actuator x2 (torso)", "QDD, 14 N·m peak, 48 V, CAN.", usd(2, 125),
         f"USD 125 each at aifitlab.com; landed est. at Rs. {LANDED}/USD", *RS00),
    comp(2, "RobStride 05 actuator x4 (shin / ankle linkage)", "QDD, 5.5 N·m peak, CAN.",
         usd(4, 110), f"USD 110 each at roboticscenter.ai (4-6 week lead); landed est. at Rs. {LANDED}/USD", *RS05),
    comp(3, "RobStride 03 actuator x1 (spare, most fall-exposed joint)", "QDD, 60 N·m peak, 9:1.",
         usd(1, 225), f"USD 225 at seeedstudio.com; landed est. at Rs. {LANDED}/USD", *RS03),
    comp(4, "Raspberry Pi 5, 8 GB", "Onboard controller running the policy and CAN-FD stack.", 8500,
         "Rs. 6,955-8,530 across Indian retailers", "https://robu.in/product/raspberry-pi-5-model-8gb/",
         "robu.in"),
    comp(5, "Structure: PLA+ filament (~5 kg) + service printing of oversize parts",
         "~3.8 kg printed parts (estimated from official STLs) plus waste; thigh halves (391 mm) exceed the P1S bed.",
         15000, "n/a -- estimate"),
    comp(6, "Bearings, shoulder screws, fasteners",
         "Per official BOM: 35x72x17 (x4), 15x21x4 (x14), 5x16x5 (x4) bearings; ISO7379 shoulder screws; M2-M5 screws.",
         10000, "n/a -- estimate, individual parts"),
    comp(7, "Power: 48 V bench supply (tethered trials), 48 V battery pack, e-stop, power cabling",
         "Tethered supply first; battery for untethered demos.", 30000, "n/a -- estimate"),
    comp(8, "Safety gantry / overhead harness",
         "Aluminium-extrusion frame with overhead tether, so falls during early walking trials don't break the robot.",
         15000, "n/a -- estimate"),
    comp(9, "Arm integration, wiring, connectors, spares, contingency",
         "Printed shoulder mounts for the SO-101 pair, CAN/power harness, connectors, spare parts.",
         0, "n/a"),
]
spent = sum(int(x["price"].replace(",", "")) for x in amir_c)
amir_c[-1]["price"] = inr(215000 - spent)
amir_total = finish(amir, amir_c, [
    {"task": "Print and assemble the legs structure; torso and ankle actuators, Pi 5, bearings/fasteners, safety gantry",
     "amount": "1,30,000"},
    {"task": "Power system, spare actuator, SO-101 arm integration, full-body demo and build guide",
     "amount": "85,000"},
])

# ----------------------------------------------------------------------------------------------
# 3. Neel: v1 AiNex -> v2 RL locomotion on the LeRobot humanoid legs (same budget).
# ----------------------------------------------------------------------------------------------
neel = revise("neel-humanoid", "SSIP Fund Application v2 -- Sim-to-Real RL Locomotion (LeRobot Humanoid)")
neel["project_title"] = "Sim-to-Real Reinforcement Learning Locomotion on the Open LeRobot Humanoid"
neel["idea"].update({
    "problem": (
        "Walking controllers trained in simulation routinely fail on the real robot: the simulated "
        "motors, sensor delays and body don't match the real ones. GPP RL Lab has trained walking and "
        "running policies for the LeRobot humanoid in NVIDIA Isaac Lab (8,192 robots in parallel; "
        "stable walking at 0.8 m/s, running up to 1.3 m/s, robust to 0.7-1.5x body-mass changes), but "
        "a simulation reward curve proves nothing about the real robot. The open question is whether "
        "this pipeline produces a policy that walks on real hardware."
    ),
    "solution": (
        "Take the lab's simulation-trained walking policy to the real LeRobot humanoid built by the "
        "companion 'Open-Source Full-Body Humanoid' project. This project funds the eight high-torque "
        "hip and knee actuators, the CAN-FD interface and the IMU, and owns the controller: (1) a "
        "single-leg bench rig to measure the real actuators' response and command latency; (2) retrain "
        "in simulation with that measured actuator model, latency randomization (from the lab's "
        "latency-robustness research) and only the sensors the real robot has; (3) deploy on the "
        "robot's Raspberry Pi 5 at 50 Hz and run walking trials on the safety gantry, from standing to "
        "walking to faster paces."
    ),
    "innovation": (
        "The deliverable is a learned walking controller running on a real open humanoid, plus the "
        "measured actuator and latency models that made it transfer -- not a vendor demo. The v1 plan "
        "(a Hiwonder AiNex) was dropped because its hobby position servos cannot follow a 50 Hz "
        "learned policy the way quasi-direct-drive actuators can; the RobStride actuators here are the "
        "class used by real RL-walking humanoids."
    ),
    "users": (
        "Labs, colleges and companies building or buying open legged robots who need a learned "
        "walking controller rather than hand-scripted motions. The product is the transfer recipe "
        "(actuator identification, latency-randomized training, deployment stack) as software and "
        "integration support; the companion project supplies the robot itself."
    ),
    "other_uses": (
        "The same recipe applies to other quasi-direct-drive legged robots. The trained skills the lab "
        "already has in simulation for this robot (bending down, reaching) are the next behaviours to "
        "transfer once walking works."
    ),
    "more_info": (
        "Revision 2 (" + DATE + "): replaces the v1 plan to buy a Hiwonder AiNex (Rs. 1,06,800 at "
        "ThinkRobotics, 2-4 week lead). Reasons: the lab's AiNex simulation model uses uncalibrated "
        "guesses for its hobby serial-bus servos, and its best simulated pick-and-place result relies "
        "on a simulator-only 'attach' shortcut, so neither result would carry over to the real "
        "robot; its stock software is open-loop keyframe playback, unrelated to RL. The same budget "
        "now buys eight of the LeRobot humanoid's twelve actuators (4x RobStride 03, 2x 02), the "
        "CAN-FD adapter and the IMU; the RealSense depth camera in v1 is dropped (walking does not "
        "need it). Known sim-to-real gaps to close: the real robot has no base-velocity sensor, so "
        "the policy is retrained without it or with an estimator; the actuator model is fitted to "
        "bench measurements; the simulated robot's arms are replaced by the SO-101 arms' mass."
    ),
    "sketch_note": (
        "diagram: Isaac Lab training (8,192 robots) with measured actuator model and latency "
        "randomization -> policy export -> Raspberry Pi 5 + CAN-FD -> RobStride actuators on the real "
        "LeRobot legs, with IMU and joint encoders closing the loop; single-leg bench rig feeds "
        "measurements back into simulation"
    ),
    "prior_art": (
        "Sim-to-real RL walking is established on well-funded platforms (e.g. Unitree, ANYmal, "
        "Berkeley research humanoids), using actuator modelling and domain randomization. We do not "
        "claim the technique. What does not exist yet is a documented, working learned controller "
        "for the open LeRobot humanoid, whose own creators report only early standing and walking "
        "results."
    ),
    "sketch_image": "images/neel-humanoid-v2-sketch.jpg",
    "roadmap_image": ROADMAP,
})
neel["idea"]["slide_summary"].update({
    "origin": ("The lab's walking policy for the LeRobot humanoid works in simulation; nobody has "
               "shown a learned controller walking on the real robot."),
    "how_it_works": ("Measure the real actuators on a single-leg rig, retrain in Isaac Lab with the "
                     "measured model and latency randomization, deploy on the robot's Pi 5 over CAN-FD."),
    "stages": ("Stage 1: single-leg rig and actuator identification. Stage 2: full-legs walking "
               "trials on the safety gantry."),
    "market": ("Teams with open legged robots who need learned walking control; sold as the transfer "
               "recipe and integration support."),
    "cost_summary": "",
})
neel_c = [
    comp(1, "RobStride 03 actuator x4 (hip pitch / knee)", "QDD, 60 N·m peak, 9:1, CAN.", usd(4, 225),
         f"USD 225 each at seeedstudio.com (USD 214 at 10+); landed est. at Rs. {LANDED}/USD", *RS03),
    comp(2, "RobStride 02 actuator x2 (hip yaw)", "QDD, 17 N·m peak, 48 V, CAN.", usd(2, 145),
         f"USD 145 each at robotopian.com; landed est. at Rs. {LANDED}/USD", *RS02),
    comp(3, "2-channel USB CAN-FD adapter", "As specified in the official BOM (SavvyCAN-FD class, 12 Mbps).",
         12000, "n/a -- estimate"),
    comp(4, "IMU breakout (BNO085)", "Orientation and angular-velocity input to the policy.", 0,
         "n/a -- estimate"),
]
neel_c[-1]["price"] = inr(155000 - sum(int(x["price"].replace(",", "")) for x in neel_c))
first = int(neel_c[0]["price"].replace(",", "")) + int(neel_c[2]["price"].replace(",", ""))
neel_total = finish(neel, neel_c, [
    {"task": "RobStride 03 x4 + CAN-FD adapter: single-leg bench rig, actuator and latency identification, retrain in simulation",
     "amount": inr(first)},
    {"task": "RobStride 02 x2 + IMU: full legs on the safety gantry, sim-to-real walking trials and documented results",
     "amount": inr(155000 - first)},
])
neel["idea"]["slide_summary"]["cost_summary"] = (
    f"Eight hip/knee actuators, CAN-FD adapter and IMU for the LeRobot humanoid -- Rs. {inr(neel_total)} "
    "total, same as v1 (see Section 9)."
)

# ----------------------------------------------------------------------------------------------
# 4. Darshan: aerial mocap -> sim-to-real RL flight control (latency-robust hover + two drones).
# ----------------------------------------------------------------------------------------------
dar = revise("darshan-drone", "SSIP Fund Application v2 -- Sim-to-Real RL Flight Control (Darshan)")
dar["project_title"] = "Sim-to-Real RL Flight Control: Latency-Robust Quadcopter Hover and Two-Drone Coordination"
dar["idea"].update({
    "problem": (
        "Drone controllers trained with reinforcement learning in simulation usually break on the real "
        "aircraft, largely because the real control loop has delay (sensing, radio, flight-controller "
        "scheduling) the simulator ignores. In simulation, GPP RL Lab has already solved exactly this: "
        "adding realistic control delay to a quadcopter hover task raised its crash rate by 26 "
        "percentage points (p = 0.00002, n = 100), and the lab's world-model belief method closed the "
        "gap to statistical insignificance (crash-rate p = 0.50). A two-drone joint policy also "
        "reached 948-950 reward, twice the single-drone ceiling. None of this has flown."
    ),
    "solution": (
        "Fly it. Phase 1: one F450 quadcopter with a Pixhawk flight controller and a Raspberry Pi 5 "
        "companion computer running the learned policy, sending attitude/thrust commands to the "
        "Pixhawk over MAVLink. A thrust test stand measures the real motors' thrust coefficient and "
        "command latency; those numbers set the simulator's randomization ranges; the "
        "latency-robust policy is retrained with the Pixhawk's action interface and flown indoors "
        "in a safety net, compared head-to-head with a policy trained without latency handling. "
        "Phase 2 (only if Phase 1 flies): a second drone for two-agent hover and formation "
        "experiments."
    ),
    "innovation": (
        "Most student drone projects stop at stabilized flight with the stock controller. Here the "
        "controller is learned in simulation and the project tests, on real hardware, a specific "
        "research claim the lab has already verified in simulation: that a world-model belief state "
        "makes a learned flight controller robust to control delay. It is also a second, completely "
        "different body for the same pipeline as the pendulum testbed, which is what makes the "
        "pipeline credible as a product."
    ),
    "users": (
        "Drone and robotics companies that want learned flight controllers (for payload changes, "
        "delayed or unreliable links) but lack in-house sim-to-real expertise; inspection and "
        "agriculture operators exploring multi-drone work. The product is the latency-robust "
        "training and deployment recipe, offered as software and integration support."
    ),
    "other_uses": (
        "The measured thrust/latency test stand and the Pixhawk offboard deployment stack are "
        "reusable for any future aerial project; the two-drone setup is the lab's first real "
        "multi-agent platform. The same latency-robust recipe is shared with the pendulum testbed, "
        "so results on one inform the other."
    ),
    "more_info": (
        "Revision 2 (" + DATE + "): replaces v1's aerial motion-capture scope. Reasons: turning drone "
        "video of people into humanoid training data is an unsolved research problem of its own; "
        "flying near people indoors is a safety risk; and the lab's humanoid training does not use "
        "motion-capture data at all. Meanwhile the drone is where the lab's strongest simulation "
        "result sits (above), and an Isaac Lab F450 model already exists in the lab's codebase. "
        "Dropped from v1: RealSense D435i (Rs. 39,500), RPLiDAR (Rs. 6,800), ground webcams "
        "(Rs. 15,000), and the Jetson Orin Nano (Rs. 34,700) -- the policy is a small network that "
        "runs on a Raspberry Pi 5. Added: optical-flow + lidar sensors for indoor position hold, a "
        "thrust/latency test stand, telemetry radios and an indoor safety net. Budget falls from "
        "Rs. 2,10,500 to Rs. 1,10,000."
    ),
    "sketch_note": (
        "diagram: thrust/latency test stand -> measured ranges -> simulation training with latency "
        "and physics randomization -> policy on Raspberry Pi 5 -> MAVLink attitude/thrust commands -> "
        "Pixhawk -> F450; Phase 2 adds a second drone for two-agent hover"
    ),
    "prior_art": (
        "RL flight control and sim-to-real transfer for quadcopters are active research areas, and "
        "the Pixhawk/PX4/ArduPilot ecosystem supports offboard control. We do not claim to invent "
        "either. The contribution is a real-flight test of a specific latency-robustness method the "
        "lab verified in simulation, with the real system's delay measured and fed back into training."
    ),
    "sketch_image": "images/darshan-drone-v2-sketch.jpg",
    "roadmap_image": ROADMAP,
})
dar["idea"]["slide_summary"].update({
    "origin": ("The lab's latency-robust flight controller closed the delay gap in simulation; this "
               "project flies it."),
    "how_it_works": ("Measure the real drone's thrust and latency, retrain in simulation with those "
                     "ranges, fly the policy from a Raspberry Pi 5 through the Pixhawk; add a second "
                     "drone for two-agent hover."),
    "stages": ("Phase 1: one drone, test stand, safety net, real-flight latency test. Phase 2: second "
               "drone and two-agent hover, funded only once Phase 1 flies."),
    "market": ("Drone and robotics companies needing learned, delay-robust flight control; sold as "
               "the training and deployment recipe."),
    "cost_summary": "",
})
old = {x["sr"]: x for x in json.loads((DATA / "darshan-drone.json").read_text())["components"]}
dar_c = [
    {**old[1], "sr": 1, "link_label": "robu.in (frame)"},  # v1 label overflowed the column
    {**old[2], "sr": 2},
    comp(3, "Companion computer: Raspberry Pi 5, 8 GB", "Runs the learned policy; MAVLink offboard commands to the Pixhawk.",
         8500, "Rs. 6,955-8,530 across Indian retailers", "https://robu.in/product/raspberry-pi-5-model-8gb/", "robu.in"),
    comp(4, "Matek 3901-L0X optical flow + lidar x2 (one per drone)", "Indoor position/height hold without GPS.",
         7800, "Rs. 3,905.70 each at rcmumbai.com", "https://rcmumbai.com/products/matek-optical-flow-lidar-sensor-3901-l0x",
         "rcmumbai.com"),
    comp(5, "Second drone: F450 combo kit + Pixhawk 2.4.8 combo", "Same verified parts as items 1-2; Phase 2 only.",
         19200, "Rs. 4,638.35 (theengineerstore.in) + Rs. 14,321 (robokits.co.in), verified 2026-08-06"),
    {**old[8], "sr": 6},
    comp(7, "Telemetry radio pairs x2 (433 MHz)", "Ground-station link for each drone.", 10400,
         "Rs. 5,165 per pair at robokits.co.in",
         "https://robokits.co.in/drones-quad-hexa-octa-fpv/fpv-video-telemetry-osd/433mhz-telemetry-module-pair-for-pixhawk-and-apm-100mw-2km-range",
         "robokits.co.in"),
    comp(8, "Thrust / latency test stand", "Load cell + HX711, optical RPM sensor, mount: measures thrust coefficient and command-to-thrust delay.",
         4000, "n/a -- estimate"),
    comp(9, "Indoor safety net enclosure + propeller guards", "Required for indoor flights of an experimental controller.",
         15000, "n/a -- estimate"),
]
# Spares/contingency folded into the batteries/RC line (item 6) to keep <= 9 rows (the form's
# Sr. column is one digit wide).
spares = 110000 - sum(int(x["price"].replace(",", "")) for x in dar_c)
dar_c[5] = {**dar_c[5], "name": dar_c[5]["name"] + "; spares (props, motors, ESCs), contingency",
            "price": inr(int(dar_c[5]["price"].replace(",", "")) + spares)}
p2 = 19200 + 3900 + 5200 + spares
dar_total = finish(dar, dar_c, [
    {"task": "Phase 1: one drone, Pi 5, flow sensor, test stand, safety net, telemetry -- measure, retrain, real-flight latency test",
     "amount": inr(110000 - p2)},
    {"task": "Phase 2: second drone, flow sensor, telemetry, spares -- two-agent hover, funded only once Phase 1 flies",
     "amount": inr(p2)},
])
dar["idea"]["slide_summary"]["cost_summary"] = (
    f"One drone plus Phase-2 second drone, test stand, safety net -- Rs. {inr(dar_total)} total, "
    "down from Rs. 2,10,500 in v1 (see Section 9)."
)

amir["idea"]["slide_summary"]["cost_summary"] = (
    f"Structure, torso/ankle actuators, power, safety gantry, arm integration -- Rs. {inr(amir_total)} "
    "total, same as v1; the leg actuators are funded by the companion RL-locomotion project."
)
mali["idea"]["slide_summary"]["cost_summary"] = (
    f"Pendulum + cart-pole rig + SO-101 arm pair + 3D printer + spares -- Rs. {inr(mali_total)} total, "
    "unchanged from v1 (see Section 9)."
)

grand = mali_total + amir_total + neel_total + dar_total
assert grand == 596000, grand
for name, d in (("mali-control-fundamentals", mali), ("amir-lerobot-humanoid", amir),
                ("neel-humanoid", neel), ("darshan-drone", dar)):
    d["idea"]["more_info"] += " " + SAVINGS_NOTE
    (DATA / f"{name}-v2.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"data/{name}-v2.json  total Rs. {d['total_cost_text']}")
print(f"grand total Rs. {inr(grand)}")
