#!/usr/bin/env python3
"""Generate the single Annexure C departmental forwarding letter covering
all 4 SSIP projects (ICT and EC are branches under one department/HOD, so
this is one letter, not one per branch -- see the 2026-08-06 correction).

Usage:
    python3 generate_department_letter.py --compile
"""
import argparse
import subprocess
import sys
from pathlib import Path

import jinja2

from generate import HERE, load_data, validate

PROJECT_FILES = [
    "data/neel-humanoid.json",
    "data/darshan-drone.json",
    "data/amir-lerobot-humanoid.json",
    "data/mali-control-fundamentals.json",
]


def build_projects():
    projects = []
    academic_year = None
    for rel in PROJECT_FILES:
        data = load_data(HERE / rel)
        academic_year = data["academic_year"]
        projects.append(
            {
                "branch": data["department"],
                "title": data["project_title"],
                "leader": data["leader"]["name"],
                "application_no": data["application_no"],
                "total": data["total_cost_text"],
            }
        )
    return projects, academic_year


def render(projects, academic_year) -> str:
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
    template = env.get_template("department-letter.tex.j2")
    return template.render(projects=projects, academic_year=academic_year)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    projects, academic_year = build_projects()
    tex = render(projects, academic_year)

    out_path = HERE / "department-letter.tex"
    out_path.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_path}")

    if args.compile:
        print(f"Compiling {out_path.name} ...")
        validate(out_path)


if __name__ == "__main__":
    main()
