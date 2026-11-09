"""Figures for the student manual from the repo itself: CAD renders of the printed parts, frames from the simulations."""
import os, glob, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
F = "planning/student-manual/figs"

def render_meshes(files, out, titles, cols):
    rows = (len(files) + cols - 1) // cols
    fig = plt.figure(figsize=(3.2 * cols, 3.0 * rows))
    for i, (f, t) in enumerate(zip(files, titles)):
        m = trimesh.load(f, force="mesh")
        if len(m.faces) > 30000:                        # keep matplotlib fast: draw a subset of faces
            m = trimesh.Trimesh(m.vertices, m.faces[np.random.default_rng(0).choice(len(m.faces), 30000, replace=False)])
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        v = m.vertices - m.vertices.mean(0)
        pc = Poly3DCollection(v[m.faces], linewidths=0, alpha=1.0)
        n = m.face_normals; shade = 0.35 + 0.65 * np.clip(n @ np.array([0.4, -0.5, 0.75]), 0, 1)
        pc.set_facecolor(np.c_[0.95 * shade, 0.62 * shade, 0.15 * shade, np.ones_like(shade)])
        ax.add_collection3d(pc)
        r = np.abs(v).max(); ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(28, -55); ax.set_axis_off()
        ext = m.extents
        if ext.max() < 1: ext = ext * 1000
        ax.set_title(f"{t}\n{ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm", fontsize=9)
    plt.tight_layout(); plt.savefig(out, dpi=140); plt.close()

P = "references/rotary-inverted-pendulum/meshes"
render_meshes([f"{P}/{n}.stl" for n in ("base", "lid", "motor plate", "arm", "pendulum")], f"{F}/pendulum_parts.png",
              ["base", "lid", "motor plate", "arm", "pendulum"], 5)
A = "planning/desi-biped/cad/out"
render_meshes([f"{A}/{n}.stl" for n in ("motor_mount", "input_shaft", "cycloid_disc", "housing", "output_flange", "front_cover")],
              f"{F}/actuator_parts.png", ["motor mount", "input shaft", "cycloid disc", "housing", "output flange", "front cover"], 6)
subprocess.run(["cp", f"{A}/mesh_check.png", f"{F}/cycloid_mesh_check.png"])
subprocess.run(["cp", "results/quad5_fig8_paths.png", f"{F}/drone_fig8.png"])
for c in ("C378", "C394"):
    subprocess.run(["cp", f"experiments/campaign/results_desi/sheets/{c}_vx0.4.jpg", f"{F}/humanoid_{c}.jpg"])
# C398 through deploy/desi_runtime in MuJoCo, heading hold on (sim2sim --heading-hold 1.0 --npz, rendered 2026-11-09)
subprocess.run(["cp", "experiments/campaign/results_desi/sheets/C398_sim2sim_h2_s2s.jpg", f"{F}/humanoid_C398.jpg"])
