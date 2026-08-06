#!/usr/bin/env python3
"""Generate a filled SSIP in-campus application packet from a JSON data file.

Usage:
    python3 generate.py data/neel-humanoid.json
    python3 generate.py data/neel-humanoid.json --compile

Reproducible pipeline for future SSIP projects: put a new project's data in
data/<project>.json (see any existing file for the schema), run this script,
and it renders template.tex.j2 into <project>.tex. --compile additionally
runs xelatex twice (needed for the page-count footer) and reports the
Overfull hbox count and page count so you don't have to trust "0 Overfull"
blindly - see validate() below.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import jinja2

HERE = Path(__file__).parent

# Standard LaTeX special-character escape, applied recursively to every
# string value loaded from JSON before it reaches the template - so JSON
# data can contain plain natural-language text (with &, %, #, _, etc.)
# without needing every author to remember to hand-escape it.
_LATEX_SPECIAL_CHARS = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _LATEX_SPECIAL_CHARS))


def tex_escape(value: str) -> str:
    return _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_SPECIAL_CHARS[m.group()], value)


# Fields that legitimately contain raw LaTeX (our own \buylink/\fillin markup
# etc.) and must NOT be escaped - currently just sketch_image, a filesystem
# path passed straight to \includegraphics (escaping e.g. "_" to "\_" would
# break the file lookup). Keep this short; prefer escaping by default and
# only exempt narrowly if something genuinely needs raw LaTeX.
_RAW_LATEX_KEYS = {"sketch_image", "roadmap_image"}


def escape_tree(obj, key=None):
    if isinstance(obj, dict):
        return {k: escape_tree(v, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [escape_tree(v, key=key) for v in obj]
    if isinstance(obj, str) and key not in _RAW_LATEX_KEYS:
        return tex_escape(obj)
    return obj


def load_data(json_path: Path) -> dict:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    data = escape_tree(data)

    # Fill sane blanks for anything a project hasn't supplied yet, so the
    # template never KeyErrors on a field that's genuinely still unknown
    # (mobile/email/bank/mentor are routinely blank for a draft).
    data.setdefault("bank", {})
    for k in ("full_name", "account_no", "bank_name", "ifsc"):
        data["bank"].setdefault(k, "")
    data.setdefault("mentor", {"name": "", "mobile": "", "email": ""})
    for k in (
        "first_name", "middle_name", "surname", "aadhar", "dob", "gender",
        "address_line1", "address_line2", "city", "state", "pincode",
        "specialization", "total_experience", "experience_academic",
        "experience_industrial", "current_job", "institute_name",
        "qualification", "phd_guided", "masters_guided", "publications",
        "patents", "achievements",
    ):
        data["mentor"].setdefault(k, "")
    for m in [data["leader"]] + data.get("members", []):
        m.setdefault("mobile", "")
        m.setdefault("email", "")
        m.setdefault("enrollment", "")
        # sem is used standalone in Form 2/3 tables; branch_sem is the
        # combined "ICT, Sem 5" display string used in Form 1's table.
        m.setdefault("sem", "")
        m.setdefault("branch_sem", "")
    data.setdefault("end_user", "GPP RL lab")
    data.setdefault("application_no", "")
    data["idea"].setdefault("sketch_image", "")
    data["idea"].setdefault("roadmap_image", "")
    data["idea"].setdefault("slide_summary", {})
    for k in ("origin", "how_it_works", "stages", "market", "cost_summary"):
        data["idea"]["slide_summary"].setdefault(k, "")
    return data


def render(data: dict) -> str:
    env = jinja2.Environment(
        block_start_string=r"\BLOCK{",
        block_end_string="}",
        variable_start_string=r"\VAR{",
        variable_end_string="}",
        comment_start_string=r"\#{",
        comment_end_string="}",
        line_statement_prefix="%%",
        trim_blocks=True,
        lstrip_blocks=True,
        loader=jinja2.FileSystemLoader(str(HERE)),
    )
    template = env.get_template("template.tex.j2")
    return template.render(**data)


def validate(tex_path: Path) -> None:
    """Compile twice (lastpage needs 2 passes) and report real numbers -
    never trust "looks done", per this project's standing verification
    discipline. Raises if Overfull count is nonzero."""
    for _ in range(2):
        subprocess.run(
            ["xelatex", "-interaction=nonstopmode", tex_path.name],
            cwd=tex_path.parent,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    log_path = tex_path.with_suffix(".log")
    log = log_path.read_text(errors="replace")
    overfull = len(re.findall(r"overfull", log, re.IGNORECASE))
    pdf_path = tex_path.with_suffix(".pdf")
    pages = "?"
    if pdf_path.exists():
        info = subprocess.run(
            ["pdfinfo", str(pdf_path)], capture_output=True, text=True
        ).stdout
        m = re.search(r"Pages:\s*(\d+)", info)
        if m:
            pages = m.group(1)
    print(f"  Overfull hbox count: {overfull}")
    print(f"  Pages: {pages}")
    if overfull:
        print("  FAIL: Overfull hboxes present - inspect before trusting this PDF.")
        sys.exit(1)
    if "of ??" in subprocess.run(
        ["pdftotext", str(pdf_path), "-"], capture_output=True, text=True
    ).stdout:
        print('  FAIL: footer shows "Page X of ??" - lastpage did not resolve.')
        sys.exit(1)
    print("  OK: 0 Overfull, footer page-count resolved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path, help="Path to project JSON data")
    parser.add_argument(
        "--compile", action="store_true", help="Also run xelatex + validate"
    )
    args = parser.parse_args()

    data = load_data(args.json_file)
    tex = render(data)

    out_path = HERE / (args.json_file.stem + ".tex")
    out_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_path}")

    if args.compile:
        print(f"Compiling {out_path.name} ...")
        validate(out_path)


if __name__ == "__main__":
    main()
