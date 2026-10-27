"""Fly an exported quad5 ONNX policy in an independent MuJoCo model with a per-motor plant and a Betaflight-style rate PID.

The training sim (env.py) models Betaflight's rate loop as an ideal first-order lag on the body rates. This check
replaces that with what the real quad does instead: rate PID at 1 kHz -> X-quad mixer -> four motors, each with its own
lag and its 0..14 N saturation, prop drag torque for yaw -> MuJoCo rigid body. A policy that only works with the
idealized loop fails here.

  venv/bin/python -m rlsim.quad5.sim2sim_mujoco results/policies/quad5_Q001 [--episodes 20]
"""
import argparse
import math

import mujoco
import numpy as np
import onnxruntime as ort

from .params import G, INT_CLAMP, INT_LEAK, QuadParams

XML = """
<mujoco>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <body name="quad" pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <geom type="box" size="0.08 0.08 0.02" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""

ARM = 0.11 / math.sqrt(2)   # motor x/y offset of a 220 mm-diagonal X frame
MOTOR_MAX_N = 14.0          # 2306.3 1700KV, 6S, 5" prop (~1.4 kgf)
YAW_K = 0.016               # prop drag torque per newton of thrust (m)
# motors: front-right, rear-right, rear-left, front-left; spin +1 = CCW seen from above (reacts with -z torque)
POS = np.array([[ARM, -ARM], [-ARM, -ARM], [-ARM, ARM], [ARM, ARM]])
SPIN = np.array([1, -1, 1, -1])
MIX = np.stack([np.ones(4), POS[:, 1], -POS[:, 0], -SPIN * YAW_K])     # [T, tau_x, tau_y, tau_z] = MIX @ thrusts
UNMIX = np.linalg.inv(MIX)


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class RatePID:
    """Betaflight-like rate loop: P and I on the rate error, D on the measured rate, scaled by inertia."""

    def __init__(self, inertia, kp=(35, 35, 25), ki=(40, 40, 20), kd=(0.35, 0.35, 0.0), i_lim=2.0):
        self.J, self.kp, self.ki, self.kd = np.array(inertia), np.array(kp), np.array(ki), np.array(kd)
        self.i, self.prev, self.i_lim = np.zeros(3), np.zeros(3), i_lim

    def __call__(self, w_cmd, w, dt):
        e = w_cmd - w
        self.i = np.clip(self.i + e * dt, -self.i_lim, self.i_lim)
        d = (w - self.prev) / dt
        self.prev = w.copy()
        return self.J * (self.kp * e + self.ki * self.i - self.kd * d)


def run_episode(sess, rng, p: QuadParams, latency_s=0.025, mass_scale=1.0, thrust_scale=1.0, kick=0.0,
                wind=0.0, obs_delay=False, seconds=10.0, motor_tau=0.03):
    mass = p.mass * mass_scale
    m = mujoco.MjModel.from_xml_string(XML.format(mass=mass, ixx=p.inertia[0], iyy=p.inertia[1], izz=p.inertia[2]))
    d = mujoco.MjData(m)
    goal = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.6, 1.6)])
    goal_yaw = rng.uniform(-math.pi, math.pi)
    d.qpos[:3] = goal + rng.uniform(-1, 1, 3)
    d.qpos[2] = max(d.qpos[2], 0.3)
    yaw, tilt, ax = rng.uniform(-math.pi, math.pi), rng.uniform(0, math.radians(30)), rng.uniform(0, 2 * math.pi)
    qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qt = np.array([math.cos(tilt / 2), math.sin(tilt / 2) * math.cos(ax), math.sin(tilt / 2) * math.sin(ax), 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qy, qt)
    d.qpos[3:7] = q
    d.qvel[:3] = rng.uniform(-1, 1, 3)
    d.qvel[3:6] = rng.uniform(-1.5, 1.5, 3)          # MuJoCo free-joint angular velocity is in the body frame
    wind_f = rng.uniform(-wind, wind, 3)
    pid = RatePID(p.inertia)
    thrusts = np.full(4, mass * G / 4)
    max_rate = np.array(p.max_rate)
    delay_steps = int(round(latency_s / m.opt.timestep))
    cmd_queue = [np.array([p.hover_thrust, 0, 0, 0])] * (delay_steps + 1)
    last_a, prev_obs = np.zeros(4, np.float32), None
    integral = sess.get_inputs()[0].shape[1] > 18
    err_int = np.zeros(3)
    sub = int(round(0.02 / m.opt.timestep))
    errs, crashed = [], False
    for k in range(int(seconds / 0.02)):
        R = quat_to_R(d.qpos[3:7])
        cy, sy = math.cos(goal_yaw), math.sin(goal_yaw)
        to_g = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1], v[2]])
        grav_b = R.T @ np.array([0, 0, -1.0])
        yaw_now = math.atan2(R[1, 0], R[0, 0])
        ye = yaw_now - goal_yaw
        w_b = d.qvel[3:6].copy()
        obs = np.concatenate([to_g(d.qpos[:3] - goal), to_g(d.qvel[:3]), grav_b, [math.sin(ye), math.cos(ye)],
                              w_b / max_rate, last_a] + ([err_int] if integral else [])).astype(np.float32)
        use = prev_obs if (obs_delay and prev_obs is not None) else obs
        prev_obs = obs
        a = np.clip(sess.run(None, {"obs": use[None]})[0][0], -1, 1)
        last_a = a.astype(np.float32)
        t_cmd = np.clip(p.hover_thrust * (1 + 1.5 * a[0]), 0, p.max_thrust_hover_ratio * p.hover_thrust)
        cmd = np.concatenate([[t_cmd], a[1:] * max_rate])
        if kick and k % 150 == 75:
            d.qvel[:3] += rng.uniform(-kick, kick, 3)
        for _ in range(sub):
            cmd_queue.append(cmd)
            eff = cmd_queue.pop(0)
            w_b = d.qvel[3:6].copy()
            tau = pid(eff[1:], w_b, m.opt.timestep)
            target = np.clip(UNMIX @ np.concatenate([[eff[0] * thrust_scale], tau]), 0.0, MOTOR_MAX_N)
            thrusts += m.opt.timestep * (target - thrusts) / motor_tau
            F, tx, ty, tz = MIX @ thrusts
            R = quat_to_R(d.qpos[3:7])
            d.xfrc_applied[1, :3] = R @ np.array([0, 0, F]) - np.array(p.drag) * d.qvel[:3] + wind_f
            d.xfrc_applied[1, 3:] = R @ np.array([tx, ty, tz])
            mujoco.mj_step(m, d)
        R = quat_to_R(d.qpos[3:7])
        dist = np.linalg.norm(d.qpos[:3] - goal)
        err_int = np.clip(err_int * INT_LEAK + 0.02 * to_g(d.qpos[:3] - goal), -INT_CLAMP, INT_CLAMP)
        if R[2, 2] < math.cos(math.radians(80)) or d.qpos[2] < 0.05 or dist > 3 or not np.isfinite(d.qpos).all():
            crashed = True
            break
        if k >= seconds / 0.04:
            errs.append(dist)
    return crashed, (float(np.median(errs)) if errs else float("nan"))


SCENARIOS = {
    "nominal": {},
    "lat50": {"latency_s": 0.050},
    "heavy_weak": {"mass_scale": 1.15, "thrust_scale": 0.8},
    "kicks_wind": {"kick": 0.6, "wind": 0.6},
    "worst": {"latency_s": 0.050, "mass_scale": 1.15, "thrust_scale": 0.8, "kick": 0.6, "wind": 0.6,
              "obs_delay": True, "motor_tau": 0.05},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="path without extension, e.g. results/policies/quad5_Q001")
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.policy + ".onnx", providers=["CPUExecutionProvider"])
    p = QuadParams()
    for name, kw in SCENARIOS.items():
        rng = np.random.default_rng(0)
        res = [run_episode(sess, rng, p, **kw) for _ in range(a.episodes)]
        crashes = sum(c for c, _ in res)
        errs = [e for c, e in res if not c]
        print(f"{name:11s} crashed {crashes}/{a.episodes}  median pos err "
              f"{100 * np.median(errs):.1f} cm" if errs else f"{name:11s} crashed {crashes}/{a.episodes}")


if __name__ == "__main__":
    main()
