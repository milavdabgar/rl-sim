#!/usr/bin/env python3
"""One shareable PDF per plan revision: a cover page (projects, totals, what changed) + the four forms of that revision.

Writes bundles/SSIP_forms_v<N>_<date>.pdf. Revision sets: v3 changed only Neel's and Amir's forms, so it reuses the
v2 testbeds and drone forms. Run after the forms are compiled (generate.py ... --compile).
"""
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "bundles"
OUT.mkdir(exist_ok=True)

REVS = [
    ("v1", "Approved original plan", "as submitted and approved",
     ["mali-control-fundamentals", "amir-lerobot-humanoid", "neel-humanoid", "darshan-drone"],
     ["Original approved applications: testbeds, LeRobot build (Amir), buy a Hiwonder AiNex (Neel), aerial motion capture (Darshan)."]),
    ("v2", "Revised after simulation results", "2026-09-27",
     ["mali-control-fundamentals-v2", "amir-lerobot-humanoid-v2", "neel-humanoid-v2", "darshan-drone-v2"],
     ["AiNex dropped (hobby servos too slow for a learned policy).",
      "Neel moves to the LeRobot humanoid's walking (imported RobStride motors).",
      "Darshan re-scoped to sim-to-real RL flight control (F450)."]),
    ("v3", "Desi-Lite biped from Indian parts", "2026-09-29",
     ["mali-control-fundamentals-v2", "amir-lerobot-humanoid-v3", "neel-humanoid-v3", "darshan-drone-v2"],
     ["Neel's project becomes the Desi-Lite biped (Berkeley Humanoid Lite on Indian-retail parts, D8108 on knees/ankles).",
      "Rs 29,000 moved from Amir's LeRobot build to Neel; LeRobot put on hold.",
      "Testbeds and drone forms unchanged from v2."]),
    ("v4", "One humanoid, split by budget (current)", "2026-10-07",
     ["mali-control-fundamentals-v4", "amir-desi-lower-v4", "neel-desi-upper-v4", "darshan-drone-v4"],
     ["One 22-joint Desi-Lite humanoid: Amir builds the lower body, Neel the upper body (budgets match the scopes).",
      "Drone redesigned: two 5-inch Kakute H7 research quads + a 3-camera tracking / human motion-capture system.",
      "Testbeds add an ST STEVAL-EDUKIT01 reference pendulum.",
      "Every component comes from the final BOM, all links checked live on 2026-10-07."]),
]
LABEL = {"mali": "Foundational testbeds", "amir": "Amir", "neel": "Neel", "darshan": "Darshan"}


def tex(s):
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("₹", "Rs ")):
        s = s.replace(a, b)
    return s


def inr(n):
    s = str(int(n)); h, t = s[:-3], s[-3:]; parts = []
    while len(h) > 2:
        parts.insert(0, h[-2:]); h = h[:-2]
    return ",".join(([h] if h else []) + parts + [t]) if len(s) > 3 else s


def rupees(txt):
    return int(txt.replace("Rs.", "").replace(",", "").strip())


for rev, title, date, forms, changes in REVS:
    rows, total = [], 0
    for f in forms:
        d = json.loads((HERE / f"data/{f}.json").read_text())
        amt = rupees(d["total_cost_text"]); total += amt
        rows.append(f"{tex(LABEL[f.split('-')[0]])} & {tex(d['project_title'])} & {d['total_cost_text'].replace('Rs. ', '')} \\\\")
    cover = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=2cm]{{geometry}}\usepackage{{booktabs,array}}\usepackage{{fontspec}}\setmainfont{{DejaVu Sans}}
\pagestyle{{empty}}
\begin{{document}}
{{\LARGE\bfseries SSIP Fund Applications --- Revision {rev[1:]}}}\\[4pt]
{{\Large {tex(title)}}}\\[2pt]
GP Palanpur RL Lab \quad {date}\\[14pt]
\begin{{tabular}}{{@{{}}p{{3.2cm}}p{{10.2cm}}r@{{}}}}\toprule
Project & Title & Budget (Rs) \\\midrule
{chr(10).join(rows)}
\midrule
\textbf{{Total}} & & \textbf{{{inr(total)}}} \\\bottomrule
\end{{tabular}}\\[16pt]
\textbf{{What changed in this revision}}
\begin{{itemize}}
{chr(10).join(r'\item ' + tex(c) for c in changes)}
\end{{itemize}}
\vspace{{10pt}}
The four complete application forms follow, in the order of the table above.
\end{{document}}
"""
    ct = OUT / f"cover_{rev}.tex"
    ct.write_text(cover, encoding="utf-8")
    subprocess.run(["xelatex", "-interaction=nonstopmode", "-output-directory", str(OUT), str(ct)], check=True,
                   stdout=subprocess.DEVNULL)
    out = OUT / f"SSIP_forms_{rev}_{date if date[0].isdigit() else 'approved'}.pdf"
    subprocess.run(["pdfunite", str(OUT / f"cover_{rev}.pdf")] + [str(HERE / f"{f}.pdf") for f in forms] + [str(out)], check=True)
    pages = subprocess.run(["pdfinfo", str(out)], capture_output=True, text=True).stdout.split("Pages:")[1].split()[0]
    print(f"{out.name}: {pages} pages, total Rs {inr(total)}")
for p in OUT.glob("cover_*.*"):
    if p.suffix in (".aux", ".log"):
        p.unlink()
