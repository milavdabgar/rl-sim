"""Render STL parts with MuJoCo's renderer (proper depth), one tile per part, with the size in mm."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, trimesh, imageio
from PIL import Image, ImageDraw, ImageFont

def tile(path, title, W=360, H=300):
    m = trimesh.load(path, force="mesh"); ext = m.extents; s = 1.0
    if ext.max() > 5: s = 0.001                       # mm -> m
    c = (m.bounds.mean(0)) * s; r = float(np.linalg.norm(ext * s)) / 2
    xml = f"""<mujoco><asset><mesh name="p" file="{os.path.abspath(path)}" scale="{s} {s} {s}"/></asset>
    <visual><headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/><global offwidth="{W}" offheight="{H}"/></visual>
    <worldbody><light pos="1 -1 2" dir="-0.4 0.4 -1"/><geom type="mesh" mesh="p" pos="{-c[0]} {-c[1]} {-c[2]}" rgba="0.93 0.6 0.15 1"/></worldbody></mujoco>"""
    mod = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(mod); mujoco.mj_forward(mod, d)
    rd = mujoco.Renderer(mod, H, W); cam = mujoco.MjvCamera(); cam.lookat[:] = 0; cam.distance = 3.0 * r
    cam.azimuth, cam.elevation = 135, -30
    rd.update_scene(d, cam); img = Image.fromarray(rd.render())
    bg = Image.new("RGB", (W, H + 46), "white"); bg.paste(img, (0, 46)); dr = ImageDraw.Draw(bg)
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    e = ext * (1000 if s == 1.0 and ext.max() < 5 else 1)
    dr.text((8, 4), title, fill="black", font=f); dr.text((8, 24), f"{e[0]:.0f} x {e[1]:.0f} x {e[2]:.0f} mm", fill="gray", font=f)
    return np.array(bg)

def sheet(items, out):
    imageio.imwrite(out, np.hstack([tile(p, t) for p, t in items]))

if __name__ == "__main__":
    P = "references/rotary-inverted-pendulum/meshes"; A = "planning/desi-biped/cad/out"; F = "planning/student-manual/figs"
    sheet([(f"{P}/{n}.stl", n) for n in ("base", "lid", "motor plate", "arm", "pendulum")], f"{F}/pendulum_parts.png")
    sheet([(f"{A}/{n}.stl", n.replace("_", " ")) for n in ("motor_mount", "input_shaft", "cycloid_disc", "housing",
                                                           "output_flange", "front_cover")], f"{F}/actuator_parts.png")
