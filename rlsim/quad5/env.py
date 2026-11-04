"""Batched GPU simulator of the 5" quad flying through Betaflight acro mode, as an rsl_rl VecEnv.

Task: hold a position goal with yaw, recover from a tilted, moving start, follow goal steps every few seconds, and
reject wind and kicks, under the latency, lag and mass/thrust errors in params.DRRanges.

Policy (50 Hz) -> action a in [-1, 1]^4 -> collective thrust T* = nominal hover * (1 + 1.5 a0), clipped to [0, 2.5 hover];
body rates w* = a[1:] * max_rate. The command reaches the plant after the env's latency, then:
    T' = (T*_scaled - T) / motor_tau            (thrust_scale: true thrust per commanded thrust, unknown to the policy)
    w' = (w* - w) / rate_tau + disturbance      (Betaflight's rate loop, closed-loop first order)
    m v' = R e3 T - m g e3 - D v + wind,  q' = q (x) [0, w] / 2      (physics at 200 Hz)

Observation (18), all in the goal's yaw frame or the body frame, so a policy works anywhere in the room:
    position error (3), velocity (3), gravity in body (3), sin/cos yaw error (2), body rates (3), last action (4)
On the robot these come from the mocap (pose, velocity by differencing) and the FC gyro over MSP.
"""
import math

import torch
from tensordict import TensorDict

from .params import G, INT_CLAMP, INT_LEAK, DRRanges, QuadParams

POLICY_DT = 0.02
SUBSTEPS = 4
PHYS_DT = POLICY_DT / SUBSTEPS
OBS_DIM = 18
ACT_DIM = 4


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_rotate(q, v):
    """Rotate body-frame v into the world frame."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inv(q, v):
    return quat_rotate(q * torch.tensor([1, -1, -1, -1], device=q.device, dtype=q.dtype), v)


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def random_quat(n, max_tilt, device):
    """Uniform yaw, tilt up to max_tilt (rad) about a random horizontal axis."""
    yaw = (torch.rand(n, device=device) * 2 - 1) * math.pi
    tilt = torch.rand(n, device=device) * max_tilt
    ax = torch.rand(n, device=device) * 2 * math.pi
    q_yaw = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
    q_tilt = torch.stack([torch.cos(tilt / 2), torch.sin(tilt / 2) * torch.cos(ax), torch.sin(tilt / 2) * torch.sin(ax),
                          0 * tilt], -1)
    return quat_mul(q_yaw, q_tilt)


class Quad5Env:
    """rsl_rl VecEnv (duck-typed: get_observations / step / reset attributes)."""

    def __init__(self, num_envs=4096, device="cuda:0", params: QuadParams | None = None, dr: DRRanges | None = None,
                 episode_s=10.0, randomize=True, seed=0, integral_obs=False):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.p, self.dr, self.randomize = params or QuadParams(), dr or DRRanges(), randomize
        self.num_actions = ACT_DIM
        # Q003: integral of the goal-frame position error as 3 extra inputs, so the policy can trim out an unknown
        # hover thrust (Q001 holds a 6 cm offset with a heavy, weak quad). The robot runtime computes it the same way.
        self.integral_obs = integral_obs
        self.obs_dim = OBS_DIM + (3 if integral_obs else 0)
        self.err_int = torch.zeros(num_envs, 3, device=device)
        self.int_leak, self.int_clamp = INT_LEAK, INT_CLAMP     # Q005 trains a non-leaky integral (leak 1.0)
        self.max_episode_length = int(episode_s / POLICY_DT)
        self.cfg = {"episode_s": episode_s, "randomize": randomize}
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        n, d = num_envs, self.device
        z3 = lambda: torch.zeros(n, 3, device=d)
        self.pos, self.vel, self.rate = z3(), z3(), z3()
        self.quat = torch.zeros(n, 4, device=d); self.quat[:, 0] = 1
        self.thrust = torch.zeros(n, device=d)
        self.goal, self.goal_yaw = z3(), torch.zeros(n, device=d)
        # Q029: moving goals. The policy sees its velocity relative to goal_vel (0 for a fixed goal, so the observation
        # is unchanged for holding). traj_frac of the training episodes fly a random figure-8 / ellipse instead of
        # goal steps; eval and the runtime set goal and goal_vel themselves.
        self.goal_vel = z3()
        self.traj_frac = 0.0
        self.traj = torch.zeros(n, dtype=torch.bool, device=d)
        self.traj_c, self.traj_p = z3(), torch.zeros(n, 6, device=d)   # centre; period, ax, ay, rot, 8-or-ellipse, dir
        self.wind, self.rate_dist = z3(), z3()
        self.last_action = torch.zeros(n, ACT_DIM, device=d)
        self.max_delay = int(round(self.dr.latency_s[1] / PHYS_DT)) + 1
        self.act_buf = torch.zeros(n, self.max_delay + 1, ACT_DIM, device=d)
        self.prev_obs = torch.zeros(n, self.obs_dim, device=d)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.kick_timer = torch.zeros(n, device=d)
        # per-env physical parameters
        self.mass, self.thrust_scale = torch.zeros(n, device=d), torch.zeros(n, device=d)
        self.rate_tau, self.motor_tau = torch.zeros(n, device=d), torch.zeros(n, device=d)
        self.drag, self.delay = z3(), torch.zeros(n, dtype=torch.long, device=d)
        self.obs_delayed = torch.zeros(n, dtype=torch.bool, device=d)
        self.ep_sums = {}
        self.thrust_smooth_w = 1.0  # Q001 trained with 0 (only the shared 0.1 smoothness term)
        self.pos_fine_w = 0.0       # Q004: sharp term so a 5 cm hover offset costs reward (the others are flat there)
        self.yaw_wide_w = 0.0       # Q006 locked yaw 180 deg off: the yaw term is flat past ~60 deg, this one is not
        self.goal_step_s = 5.0      # mean time between goal steps (eval sets inf for a pure hold test)
        self.fixed = {}             # eval: per-env parameter tensors to pin after each reset, e.g. {"delay": 10}
        # Q020: real-mocap effects, scaled by mocap_real (0 = off, 1 = the training level): the tag plate mounted a
        # little off the body axes (constant attitude error, up to 2 deg tilt / 3 deg yaw), dropped frames (pose and
        # velocity frozen for 20-80 ms, as the runtime's MocapReceiver holds its last values; 3% chance per step), and
        # velocity noise correlated over steps like the receiver's EMA (3 cm/s on top of the white noise).
        self.mocap_real = 0.0
        self.q_mount = torch.zeros(n, 4, device=d); self.q_mount[:, 0] = 1
        self.freeze = torch.zeros(n, dtype=torch.long, device=d)
        self.vel_cn = z3()
        self.mocap_last = torch.zeros(n, 11, device=d)
        self._reset(torch.arange(n, device=d))
        self.obs = self._observe()

    # ------------------------------------------------------------------ helpers
    def _u(self, ids, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(len(ids), *shape, device=self.device, generator=self.gen)

    def _new_goal(self, ids, around=None):
        g = self._u(ids, -1.0, 1.0, 3)
        g[:, 2] = self._u(ids, 0.6, 1.6)
        if around is not None:      # a step of up to 0.8 m from the current goal, kept inside the box
            g = (around + self._u(ids, -0.8, 0.8, 3)).clamp(torch.tensor([-1.5, -1.5, 0.5], device=self.device),
                                                              torch.tensor([1.5, 1.5, 1.8], device=self.device))
        self.goal[ids] = g
        self.goal_yaw[ids] = self._u(ids, -math.pi, math.pi)

    def _reset(self, ids):
        if len(ids) == 0:
            return
        p, dr, r = self.p, self.dr, self.randomize
        one = lambda rng: self._u(ids, *rng) if r else torch.ones(len(ids), device=self.device)
        self.mass[ids] = p.mass * one(dr.mass)
        self.thrust_scale[ids] = one(dr.thrust_scale)
        self.rate_tau[ids] = p.rate_tau * one(dr.rate_tau)
        self.motor_tau[ids] = p.motor_tau * one(dr.motor_tau)
        self.drag[ids] = torch.tensor(p.drag, device=self.device) * (self._u(ids, *dr.drag, 3) if r else 1)
        lat = self._u(ids, *dr.latency_s) if r else torch.full((len(ids),), p.latency, device=self.device)
        self.delay[ids] = (lat / PHYS_DT).round().long().clamp(0, self.max_delay)
        self.obs_delayed[ids] = (torch.rand(len(ids), device=self.device, generator=self.gen) < dr.obs_delay_prob) \
            if r else torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        self.wind[ids] = self._u(ids, -dr.wind_n, dr.wind_n, 3) if r else 0
        self.rate_dist[ids] = 0
        self.err_int[ids] = 0
        self._new_goal(ids)
        self.goal_vel[ids] = 0
        self.traj[ids] = False
        if r and self.traj_frac > 0:            # no extra random draws otherwise: the older evals stay reproducible
            self._traj_reset(ids)
        self.pos[ids] = self.goal[ids] + self._u(ids, -1.0, 1.0, 3)
        self.pos[ids, 2] = self.pos[ids, 2].clamp(min=0.3)
        self.vel[ids] = self._u(ids, -1.0, 1.0, 3)
        self.quat[ids] = random_quat(len(ids), math.radians(30), self.device)
        self.rate[ids] = self._u(ids, -1.5, 1.5, 3)
        self.thrust[ids] = self.mass[ids] * G
        hover_cmd = torch.zeros(len(ids), ACT_DIM, device=self.device)
        hover_cmd[:, 0] = p.hover_thrust                # the buffer holds physical commands (N, rad/s)
        self.act_buf[ids] = hover_cmd[:, None]
        self.last_action[ids] = 0
        self.kick_timer[ids] = self._u(ids, *dr.kick_every_s)
        self.episode_length_buf[ids] = 0
        s = self.mocap_real if r else 0.0
        yaw_m = self._u(ids, -1, 1) * math.radians(3) * s
        tilt_m, ax = self._u(ids, 0, 1) * math.radians(2) * s, self._u(ids, 0, 2 * math.pi)
        zero = 0 * yaw_m
        self.q_mount[ids] = quat_mul(torch.stack([torch.cos(yaw_m / 2), zero, zero, torch.sin(yaw_m / 2)], -1),
                                     torch.stack([torch.cos(tilt_m / 2), torch.sin(tilt_m / 2) * torch.cos(ax),
                                                  torch.sin(tilt_m / 2) * torch.sin(ax), zero], -1))
        self.freeze[ids], self.vel_cn[ids] = 0, 0
        for k, v in self.fixed.items():
            getattr(self, k)[ids] = v

    def _traj_reset(self, ids):
        self.traj[ids] = self._u(ids, 0, 1) < self.traj_frac
        self.traj_c[ids] = self.goal[ids].clamp(torch.tensor([-0.9, -0.9, 0.7], device=self.device),
                                                torch.tensor([0.9, 0.9, 1.5], device=self.device))
        self.traj_p[ids] = torch.stack([self._u(ids, 3.0, 12.0), self._u(ids, 0.2, 0.6), self._u(ids, 0.1, 0.4),
                                        self._u(ids, 0, 2 * math.pi), (self._u(ids, 0, 1) < 0.5).float(),
                                        torch.sign(self._u(ids, -1, 1))], -1)
        self.goal[ids] = torch.where(self.traj[ids, None], self.traj_c[ids], self.goal[ids])

    def _traj_goal(self):
        """Goal and goal velocity on each trajectory env's figure-8 (x = ax sin w, y = ay sin 2w) or ellipse
        (ax sin w, ay (1 - cos w)), rotated by rot, starting at the centre after 1 s at rest."""
        k = self.traj.nonzero().squeeze(-1)
        per, ax, ay, rot, eight, sgn = self.traj_p[k].unbind(-1)
        t = (self.episode_length_buf[k].float() * POLICY_DT - 1.0).clamp(min=0)
        w0 = sgn * 2 * math.pi / per
        w = w0 * t
        moving = (t > 0).float()
        x, vx = ax * torch.sin(w), ax * w0 * torch.cos(w) * moving
        y = torch.where(eight > 0, ay * torch.sin(2 * w), ay * (1 - torch.cos(w)))
        vy = torch.where(eight > 0, 2 * ay * w0 * torch.cos(2 * w), ay * w0 * torch.sin(w)) * moving
        cr, sr = torch.cos(rot), torch.sin(rot)
        z = torch.zeros_like(x)
        self.goal[k] = self.traj_c[k] + torch.stack([cr * x - sr * y, sr * x + cr * y, z], -1)
        self.goal_vel[k] = torch.stack([cr * vx - sr * vy, sr * vx + cr * vy, z], -1)

    def _observe(self):
        p = self.p
        cy, sy = torch.cos(self.goal_yaw), torch.sin(self.goal_yaw)

        def to_goal_frame(v):       # world -> goal-yaw frame
            return torch.stack([cy * v[:, 0] + sy * v[:, 1], -sy * v[:, 0] + cy * v[:, 1], v[:, 2]], -1)

        mocap = self.randomize and self.mocap_real > 0
        q_seen = quat_mul(self.quat, self.q_mount) if mocap else self.quat     # the attitude the tag reports
        grav = quat_rotate_inv(q_seen, torch.tensor([0.0, 0, -1], device=self.device).expand_as(self.pos))
        yaw_err = yaw_of(q_seen) - self.goal_yaw
        o = torch.cat([to_goal_frame(self.pos - self.goal), to_goal_frame(self.vel - self.goal_vel), grav,
                       torch.sin(yaw_err)[:, None], torch.cos(yaw_err)[:, None],
                       self.rate / torch.tensor(p.max_rate, device=self.device), self.last_action], -1)
        if self.integral_obs:
            o = torch.cat([o, self.err_int], -1)
        if self.randomize:
            nz = self.dr.obs_noise
            scale = torch.tensor([nz["pos"]] * 3 + [nz["vel"]] * 3 + [nz["grav"]] * 3 + [0, 0] + [nz["rate"]] * 3
                                 + [0] * (4 + self.obs_dim - OBS_DIM), device=self.device)
            o = o + scale * torch.randn(o.shape, device=self.device, generator=self.gen)
        if mocap:
            s, n = self.mocap_real, self.num_envs
            self.vel_cn = 0.7 * self.vel_cn + 0.714 * 0.03 * s * torch.randn(n, 3, device=self.device, generator=self.gen)
            o[:, 3:6] += self.vel_cn
            start = (self.freeze == 0) & (self.episode_length_buf > 0) \
                & (torch.rand(n, device=self.device, generator=self.gen) < 0.03 * s)
            steps = torch.randint(1, 5, (n,), device=self.device, generator=self.gen)
            self.freeze = torch.where(start, steps, (self.freeze - 1).clamp(min=0))
            o[:, :11] = torch.where((self.freeze > 0)[:, None], self.mocap_last, o[:, :11])
            self.mocap_last = o[:, :11].clone()
        return o

    def get_observations(self):
        return TensorDict({"policy": self.obs}, batch_size=[self.num_envs])

    # ------------------------------------------------------------------ step
    def step(self, actions):
        p, n = self.p, self.num_envs
        a = actions.clamp(-1, 1)
        # thrust is commanded relative to the NOMINAL hover thrust; true mass and thrust_scale are unknown to the policy
        t_cmd = (p.hover_thrust * (1 + 1.5 * a[:, 0])).clamp(0, p.max_thrust_hover_ratio * p.hover_thrust)
        w_cmd = a[:, 1:] * torch.tensor(p.max_rate, device=self.device)
        cmd = torch.cat([t_cmd[:, None], w_cmd], -1)
        idx = torch.arange(n, device=self.device)
        e3 = torch.tensor([0.0, 0, 1], device=self.device).expand(n, 3)
        for _ in range(SUBSTEPS):
            self.act_buf = torch.roll(self.act_buf, 1, dims=1)
            self.act_buf[:, 0] = cmd
            eff = self.act_buf[idx, self.delay]
            self.thrust += PHYS_DT * (eff[:, 0] * self.thrust_scale - self.thrust) / self.motor_tau
            if self.randomize:
                self.rate_dist += self.dr.rate_dist * math.sqrt(PHYS_DT) * torch.randn(n, 3, device=self.device,
                                                                                     generator=self.gen)
                self.rate_dist *= 0.995
            self.rate += PHYS_DT * ((eff[:, 1:] - self.rate) / self.rate_tau[:, None] + self.rate_dist)
            f = quat_rotate(self.quat, e3) * self.thrust[:, None] - self.drag * self.vel + self.wind
            f[:, 2] -= self.mass * G
            self.vel += PHYS_DT * f / self.mass[:, None]
            self.pos += PHYS_DT * self.vel
            dq = torch.cat([torch.zeros(n, 1, device=self.device), self.rate], -1)
            self.quat = self.quat + 0.5 * PHYS_DT * quat_mul(self.quat, dq)
            self.quat = self.quat / self.quat.norm(dim=-1, keepdim=True)
        # gusts / bumps
        if self.randomize:
            self.kick_timer -= POLICY_DT
            kick = self.kick_timer <= 0
            if kick.any():
                k = kick.nonzero().squeeze(-1)
                self.vel[k] += self._u(k, -self.dr.kick_mps, self.dr.kick_mps, 3)
                self.kick_timer[k] = self._u(k, *self.dr.kick_every_s)
        # goal steps every ~5 s
        step_goal = (torch.rand(n, device=self.device, generator=self.gen) < POLICY_DT / self.goal_step_s) & ~self.traj
        if self.traj.any():
            self._traj_goal()
        if step_goal.any():
            k = step_goal.nonzero().squeeze(-1)
            self._new_goal(k, around=self.goal[k])

        if self.integral_obs:
            e, cy, sy = self.pos - self.goal, torch.cos(self.goal_yaw), torch.sin(self.goal_yaw)
            e_g = torch.stack([cy * e[:, 0] + sy * e[:, 1], -sy * e[:, 0] + cy * e[:, 1], e[:, 2]], -1)
            self.err_int = (self.err_int * self.int_leak + POLICY_DT * e_g).clamp(-self.int_clamp, self.int_clamp)
        self.episode_length_buf += 1
        rew, terms = self._reward(a)
        grav_z = quat_rotate(self.quat, e3)[:, 2]
        dist = (self.pos - self.goal).norm(dim=-1)
        crashed = (grav_z < math.cos(math.radians(80))) | (self.pos[:, 2] < 0.05) | (dist > 3.0) \
            | ~torch.isfinite(self.pos).all(-1)
        rew = torch.where(crashed, rew - 20.0, rew)
        time_out = self.episode_length_buf >= self.max_episode_length
        done = crashed | time_out
        for k, v in terms.items():
            self.ep_sums[k] = self.ep_sums.get(k, torch.zeros(n, device=self.device)) + v
        extras = {"time_outs": time_out, "log": {}}
        ids = done.nonzero().squeeze(-1)
        self.last_action = a        # before the resets, which zero it for new episodes
        if len(ids):
            for k, v in self.ep_sums.items():
                extras["log"][f"/rew_{k}"] = (v[ids] / self.episode_length_buf[ids]).mean()
                v[ids] = 0
            extras["log"]["/crash_frac"] = crashed[ids].float().mean()
            extras["log"]["/pos_err_at_end"] = dist[ids].mean()
            self._reset(ids)
        obs = self._observe()
        self.obs = torch.where(self.obs_delayed[:, None], self.prev_obs, obs)
        self.obs[ids] = obs[ids]
        self.prev_obs = obs
        return self.get_observations(), rew, done.long(), extras

    def _reward(self, a):
        e = self.pos - self.goal
        dist2 = (e * e).sum(-1)
        up = quat_rotate(self.quat, torch.tensor([0.0, 0, 1], device=self.device).expand_as(self.pos))[:, 2]
        yaw_err = torch.atan2(torch.sin(yaw_of(self.quat) - self.goal_yaw), torch.cos(yaw_of(self.quat) - self.goal_yaw))
        terms = {
            "pos": 1.0 * torch.exp(-dist2 / 0.1) + 0.5 * torch.exp(-dist2 / 1.0),
            "pos_lin": -0.2 * dist2.sqrt(),
            "pos_fine": self.pos_fine_w * torch.exp(-dist2 / 0.0025),
            "vel": -0.03 * ((self.vel - self.goal_vel) ** 2).sum(-1),
            "up": 0.2 * up,
            "yaw": 0.2 * torch.exp(-yaw_err ** 2 / 0.25),
            "yaw_wide": self.yaw_wide_w * 0.5 * (1 + torch.cos(yaw_err)),
            "rate": -0.01 * (self.rate ** 2).sum(-1),
            "smooth": -0.1 * ((a - self.last_action) ** 2).sum(-1),
            # Q002: Q001's thrust command chattered under randomization (0.8-1.3x hover step to step)
            "thrust_smooth": -self.thrust_smooth_w * (a[:, 0] - self.last_action[:, 0]) ** 2,
        }
        return sum(terms.values()) * 1.0, terms

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        self.obs = self._observe()
        return self.get_observations()
