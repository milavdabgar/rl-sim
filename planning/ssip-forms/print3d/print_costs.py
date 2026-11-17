#!/usr/bin/env python3
"""3D-printing cost comparison for the four SSIP projects (Nov 2026) -> print3d/tables.tex

Same-file test quotes (17 Nov 2026), all GST-inclusive, 0.20 mm standard quality, 20% infill, black:
  base.stl (pendulum base, 66.6 cm3, 87x87x70 mm) and arm.stl (pendulum arm, 38.2 cm3), both from the open-source
  rotary-inverted-pendulum repo, uploaded to each vendor's own instant-quote page.
"Design grams" = Voltomni's estimate (4 walls x 0.42 mm, 8% waste), the same basis as the parts list, so each
vendor's rate below is "rupees per design gram" and already absorbs how heavily that vendor slices the part.
"""
import json, math, pathlib

HERE = pathlib.Path(__file__).parent
Q = json.loads((HERE / "quotes.json").read_text())
DESIGN_G = {"base": {"PLA": 89.2, "PETG": 91.4}, "arm": {"PLA": 31.2, "PETG": 31.9}}
SETUP_GST = 29 * 1.18          # Voltomni setup fee per file (job), with GST; Rs 29 from 17 Nov 2026 14:45 (was Rs 99)


def rate(v, mat):
    """Rs per design gram (GST incl.) from the two test parts; Voltomni without its per-job setup fee."""
    tot = 0.0
    for part in ("base", "arm"):
        p = Q[v][part][mat]
        if p is None or isinstance(p, str):
            return None
        tot += p - (SETUP_GST if v == "Voltomni" else 0)
    return tot / (DESIGN_G["base"][mat] + DESIGN_G["arm"][mat])


def disc(copies, v):            # published quantity breaks (same file): Voltomni and Zbotic; the others list none
    if v not in ("Voltomni", "Zbotic"):
        return 0.0
    return 0.20 if copies >= 50 else .15 if copies >= 25 else .10 if copies >= 10 else .05 if copies >= 5 else 0.0


# project, item, grams per copy, copies, distinct files, material, basis
LINES = [
    ("Amir", "D8108 cycloid actuator set (housing, motor mount, disc, flange, cover, shaft)", 170, 12, 6, "PETG", "measured STL, 40\\% infill"),
    ("Amir", "Leg links, hip and pelvis brackets, feet (Berkeley Humanoid Lite CAD)", 500, 2, 10, "PLA", "estimate, handbook ch.~10"),
    ("Amir", "Re-print allowance after the first fit check", 700, 1, 10, "PLA", "allowance"),
    ("Neel", "D8108 shoulder-pitch actuator set", 170, 2, 6, "PETG", "measured STL, 40\\% infill"),
    ("Neel", "5010 arm actuator set (smaller housing)", 130, 8, 6, "PETG", "estimate, scaled"),
    ("Neel", "Arm links, torso brackets, gripper mounts", 250, 2, 10, "PLA", "estimate, handbook ch.~11"),
    ("Neel", "Re-print allowance", 400, 1, 8, "PLA", "allowance"),
    ("Bhavin", "Rotary pendulum set (base, lid, motor plate, arm, pendulum)", 170, 2, 5, "PLA", "measured STL"),
    ("Bhavin", "Cart-pole carriage, motor and idler mounts, pole hub, end stops", 400, 1, 6, "PLA", "estimate"),
    ("Bhavin", "Bench actuator + fit-test coupons (bearing seats, insert holes)", 270, 1, 8, "PETG", "measured + estimate"),
    ("Bhavin", "SO-101 spare parts (gripper jaw, wrist)", 150, 1, 4, "PLA", "estimate"),
    ("Darshan", "Prop guards (one set per quad)", 120, 2, 2, "PETG", "estimate"),
    ("Darshan", "Pi mount and AprilTag plate holder", 40, 2, 2, "PLA", "estimate"),
    ("Darshan", "Mocap camera clamps", 25, 4, 1, "PLA", "estimate"),
]
VENDORS = ["Voltomni", "Robu", "Zbotic", "Fabrilox", "IamRapid", "Partwork"]
EST = Q.get("_est", {})          # vendor -> list of "part.MAT" that are estimates from published rates


def is_est(v, part, mat):
    e = EST.get(v, [])
    return e == "all" or f"{part}.{mat}" in e


def cell(v, part, mat):
    return ("$\\sim$" if is_est(v, part, mat) else "") + rs(Q[v][part][mat])

TEAM = {"Amir": "Amir: humanoid legs", "Neel": "Neel: humanoid upper body", "Bhavin": "Bhavin: testbeds",
        "Darshan": "Darshan: drone and mocap"}


def line_cost(v, g, copies, files, mat):
    r = rate(v, mat)
    if r is None:
        return None
    c = g * copies * r * (1 - disc(copies, v))
    if v == "Voltomni":
        c += files * SETUP_GST
    return c


def rs(x):
    if x is None:
        return "--"
    s = f"{round(x):,}"
    # Indian grouping
    n = str(round(x)); head, tail = n[:-3], n[-3:]
    if head:
        head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        return head + "," + tail
    return tail


def main():
    out = []
    # quotes table
    out.append("% --- same-file quotes")
    out.append("\\newcommand{\\quoterows}{%")
    for part, name in (("base", "Pendulum base, 66.6 cm\\textsuperscript{3}, 87$\\times$87$\\times$70 mm"),
                       ("arm", "Pendulum arm, 38.2 cm\\textsuperscript{3}, 74$\\times$28$\\times$28 mm")):
        for mat, lab in (("PLA", "PLA / PLA+"), ("PETG", "PETG")):
            cells = " & ".join(cell(v, part, mat) for v in VENDORS)
            out.append(f"{name} & {lab} & {cells} \\\\ \\hline")
    out.append("}")
    out.append("\\newcommand{\\raterows}{%")
    for mat, lab in (("PLA", "PLA / PLA+"), ("PETG", "PETG")):
        cells = " & ".join("--" if rate(v, mat) is None else f"{rate(v, mat):.2f}" for v in VENDORS)
        out.append(f"{lab} & {cells} \\\\ \\hline")
    out.append("}")
    # parts list + per-line cost
    out.append("\\newcommand{\\partrows}{%")
    tot_g = 0
    for team in TEAM:
        out.append(f"\\multicolumn{{6}}{{|l|}}{{\\textbf{{{TEAM[team]}}}}} \\\\ \\hline")
        for t, item, g, c, f, mat, basis in LINES:
            if t != team:
                continue
            tot_g += g * c
            out.append(f"{item} & {c} & {g} & {rs(g * c)} & {'PETG' if mat == 'PETG' else 'PLA+'} & {basis} \\\\ \\hline")
    out.append(f"\\multicolumn{{3}}{{|r|}}{{\\textbf{{Total}}}} & \\textbf{{{rs(tot_g)}}} & \\multicolumn{{2}}{{l|}}{{\\textbf{{{tot_g / 1000:.2f} kg}}}} \\\\ \\hline")
    out.append("}")
    out.append("\\newcommand{\\costrows}{%")
    grand = {v: 0.0 for v in VENDORS}
    for team in TEAM:
        sub = {v: 0.0 for v in VENDORS}
        g_team = 0
        for t, item, g, c, f, mat, basis in LINES:
            if t != team:
                continue
            g_team += g * c
            for v in VENDORS:
                x = line_cost(v, g, c, f, mat)
                sub[v] = None if (x is None or sub[v] is None) else sub[v] + x
        for v in VENDORS:
            grand[v] = None if (sub[v] is None or grand[v] is None) else grand[v] + sub[v]
        out.append(f"{TEAM[team]} & {rs(g_team)} & " + " & ".join(rs(sub[v]) for v in VENDORS) + " \\\\ \\hline")
    out.append(f"\\textbf{{All four projects}} & \\textbf{{{rs(tot_g)}}} & " + " & ".join(f"\\textbf{{{rs(grand[v])}}}" for v in VENDORS) + " \\\\ \\hline")
    out.append("}")
    for v in VENDORS:
        key = {"Voltomni": "A", "Robu": "B", "Zbotic": "C", "Fabrilox": "D", "IamRapid": "E", "Partwork": "F"}[v]
        out.append(f"\\newcommand{{\\total{key}}}{{{rs(grand[v])}}}")
    out.append(f"\\newcommand{{\\totalgrams}}{{{tot_g / 1000:.1f}}}")
    (HERE / "tables.tex").write_text("\n".join(out) + "\n")
    for v in VENDORS:
        print(v, "rate PLA", rate(v, "PLA"), "PETG", rate(v, "PETG"), "total", grand[v])
    print("grams", tot_g)


if __name__ == "__main__":
    main()
