"""Fit a stand run (log_stand.py) to the numbers the runtime and the sim use.

  thrust curve   total thrust (N) vs throttle (us) at v_ref, from the static sweep (load cell, last 1.5 s of each
                 2.5 s level, zero drift interpolated between the two tares, scaled to v_ref by (v_ref / V)^2);
                 -> FcConfig.throttle_us / thrust_n (the runtime's thrust_to_throttle), via run_quad --stand
  k_T            thrust per sum of rpm^2, from the same levels; turns the 200 Hz DShot rpm into a thrust trace
  dead time      throttle send -> first motor response, from the steps (rpm thrust trace, first order + delay fit,
                 each telemetry sample stamped at the midpoint of its request and reply); this is the UART -> MSP ->
                 Betaflight -> ESC part of params.latency, which also holds the mocap delay (--mocap-latency)
  motor_tau      time constant of that thrust trace -> params.motor_tau
  hover, cap     hover throttle for --mass, and whether 2000 us lands on the policy's 2.5x hover cap
                 (if not, the throttle_limit_percent to set before re-running the sweep)

  venv/bin/python -m deploy.quad5_stand.fit_stand stand_runs/run1 [--mass 0.62] [--write-params]
writes <run>/stand_fit.json (and with --write-params, patches mass / motor_tau / latency in rlsim/quad5/params.py).
"""
import argparse
import csv
import json
import os
import re

import numpy as np
from scipy.optimize import least_squares

from deploy.quad5_runtime.mapping import FcConfig
from rlsim.quad5.params import G, DRRanges, QuadParams

PARAMS_PY = os.path.join(os.path.dirname(__file__), "..", "..", "rlsim", "quad5", "params.py")


def load(run):
    def rd(name):
        with open(os.path.join(run, name)) as f:
            r = csv.reader(f)
            head = next(r)
            rows = list(r)
        return {h: np.array([row[i] for row in rows], dtype=object if h == "phase" else float) for i, h in enumerate(head)}
    return rd("cmd.csv"), rd("fc.csv"), rd("lc.csv"), rd("tare.csv"), json.load(open(os.path.join(run, "meta.json")))


def segments(cmd, t_end):
    """(t_start, t_stop, throttle, phase) for each command."""
    t = list(cmd["t"]) + [t_end]
    return [(t[i], t[i + 1], cmd["throttle_us"][i], cmd["phase"][i]) for i in range(len(cmd["t"]))]


def fit_static(segs, fc, lc, tare, counts_per_n, v_ref):
    zero = lambda t: np.interp(t, tare["t"], tare["raw"])
    thrust_lc = (lc["raw"] - zero(lc["t"])) / counts_per_n           # + = weight direction
    rows = []
    for t0, t1, us, ph in segs:
        if ph != "sweep":
            continue
        m = (lc["t"] > t1 - 1.5) & (lc["t"] < t1 - 0.1)
        f = (fc["t_rx"] > t1 - 1.5) & (fc["t_rx"] < t1 - 0.1)
        if m.sum() < 20 or f.sum() < 20:
            continue
        rpm = np.stack([fc[f"rpm{i}"][f] for i in range(1, 5)], 1)
        rows.append((us, thrust_lc[m].mean(), thrust_lc[m].std(), fc["vbat"][f].mean(), (rpm ** 2).sum(1).mean(),
                     rpm.mean(0)))
    us = np.array([r[0] for r in rows])
    T = np.array([r[1] for r in rows])
    sign = 1.0 if np.corrcoef(us, T)[0, 1] > 0 else -1.0             # stand mounted so thrust presses or pulls
    T = sign * T
    vb = np.array([r[3] for r in rows])
    T_ref = T * (v_ref / vb) ** 2
    rpm2 = np.array([r[4] for r in rows])
    k_T = float((rpm2 @ T) / (rpm2 @ rpm2))
    levels = np.unique(us)
    up_down = [T_ref[us == u] for u in levels]
    curve = np.array([x.mean() for x in up_down])
    hyst = max((x.max() - x.min()) for x in up_down)
    curve = np.maximum.accumulate(np.maximum(curve, 0.0)) + 1e-4 * np.arange(len(curve))   # strictly increasing
    spread = [np.ptp(r[5]) / r[5].mean() for r in rows if r[5].mean() > 0]
    return dict(throttle_us=levels.tolist(), thrust_n=curve.round(4).tolist(), k_T=k_T, sign=sign,
                hysteresis_n=float(hyst), rpm_spread=float(np.median(spread)), vbat=(float(vb.min()), float(vb.max())),
                kT_resid=float(np.std(T - k_T * rpm2)), noise_n=float(np.median([r[2] for r in rows])))


def step_model(x, t):
    y0, y1, L, tau = x
    s = np.clip(t - L, 0, None)
    return y0 + (y1 - y0) * (1 - np.exp(-s / max(tau, 1e-4)))


def fit_steps(segs, fc, k_T):
    t_mid = 0.5 * (fc["t_req"] + fc["t_rx"])
    y = k_T * sum(fc[f"rpm{i}"] ** 2 for i in range(1, 5))
    out = []
    prev = None
    for t0, t1, us, ph in segs:
        if ph == "step" and prev is not None and prev[3] == "step" and us != prev[2]:
            m = (t_mid > t0 - 0.05) & (t_mid < min(t1, t0 + 0.3))
            tt, yy = t_mid[m] - t0, y[m]
            if len(tt) < 20:
                continue
            y0, y1 = yy[tt < 0].mean(), yy[tt > 0.2].mean()
            best = None
            for L0 in (0.005, 0.015, 0.03):
                sol = least_squares(lambda x: step_model(x, tt) - yy, [y0, y1, L0, 0.03],
                                    bounds=([-np.inf, -np.inf, 0, 0.002], [np.inf, np.inf, 0.1, 0.2]))
                if best is None or sol.cost < best.cost:
                    best = sol
            out.append((us > prev[2], *best.x))
        prev = (t0, t1, us, ph)
    up = np.array([o for o in out if o[0]])[:, 1:]
    dn = np.array([o for o in out if not o[0]])[:, 1:]
    return dict(n_steps=len(out), dead_time=float(np.median([o[3] for o in out])),
                tau=float(np.median([o[4] for o in out])),
                tau_up=float(np.median(up[:, 3])), tau_down=float(np.median(dn[:, 3])),
                dead_time_iqr=float(np.subtract(*np.percentile([o[3] for o in out], [75, 25]))))


def patch_params(values):
    s = open(PARAMS_PY).read()
    for name, v in values.items():
        s, n = re.subn(rf"^(    {name}: float = )[0-9.e-]+", rf"\g<1>{v:.3f}", s, flags=re.M)
        assert n == 1, name
    open(PARAMS_PY, "w").write(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mass", type=float, default=None, help="all-up flying mass, kg (default: meta.json)")
    ap.add_argument("--mocap-latency", type=float, default=0.010, help="camera exposure -> Pi, s (from the camera check)")
    ap.add_argument("--write-params", action="store_true")
    a = ap.parse_args()
    cmd, fc, lc, tare, meta = load(a.run)
    cfg, p, dr = FcConfig(), QuadParams(), DRRanges()
    segs = segments(cmd, fc["t_rx"][-1])
    st = fit_static(segs, fc, lc, tare, meta["counts_per_n"], cfg.v_ref)
    sp = fit_steps(segs, fc, st["k_T"])
    mass = a.mass or meta.get("mass_kg") or p.mass
    hover_n = mass * G
    us, T = np.array(st["throttle_us"]), np.array(st["thrust_n"])
    hover_us = float(np.interp(hover_n, T, us))
    cap_ratio = T[-1] / hover_n
    latency = sp["dead_time"] + a.mocap_latency
    fit = dict(st, **{f"step_{k}": v for k, v in sp.items()}, v_ref=cfg.v_ref, mass=mass, hover_us=hover_us,
               thrust_at_max_over_hover=float(cap_ratio), motor_tau=sp["tau"], latency=latency,
               mocap_latency=a.mocap_latency)
    json.dump(fit, open(os.path.join(a.run, "stand_fit.json"), "w"), indent=1)

    print(f"static sweep: {len(us)} levels, {st['vbat'][0]:.1f}-{st['vbat'][1]:.1f} V, load-cell noise "
          f"{1000 * st['noise_n']:.0f} mN, up/down hysteresis {st['hysteresis_n']:.2f} N"
          f"{'' if st['sign'] > 0 else ' (load cell reads thrust as negative weight: fine)'}")
    print("  throttle us : " + " ".join(f"{u:5.0f}" for u in us[::2]))
    print(f"  thrust N    : " + " ".join(f"{x:5.2f}" for x in T[::2]) + f"   (at {cfg.v_ref:g} V)")
    print(f"  k_T {st['k_T']:.3e} N/rpm^2 (residual {st['kT_resid']:.2f} N), motor rpm spread {100 * st['rpm_spread']:.1f}%")
    print(f"steps: {sp['n_steps']} edges, dead time {1000 * sp['dead_time']:.1f} ms (IQR {1000 * sp['dead_time_iqr']:.1f}),"
          f" thrust tau {1000 * sp['tau']:.1f} ms (up {1000 * sp['tau_up']:.1f}, down {1000 * sp['tau_down']:.1f})")
    print(f"mass {mass:.3f} kg -> hover {hover_n:.2f} N at {hover_us:.0f} us; 2000 us gives {cap_ratio:.2f}x hover "
          f"(policy cap {p.max_thrust_hover_ratio}x)")
    warn = []
    if abs(cap_ratio / p.max_thrust_hover_ratio - 1) > 0.08:
        warn.append(f"set throttle_limit_percent to about {np.sqrt(p.max_thrust_hover_ratio / cap_ratio):.2f} x the "
                    f"current value, then re-run the sweep (the curve must be measured with the final limit)")
    if not dr.motor_tau[0] * p.motor_tau <= sp["tau"] <= dr.motor_tau[1] * p.motor_tau:
        warn.append(f"motor_tau {1000 * sp['tau']:.0f} ms is outside the trained range: retrain with the new nominal")
    if not dr.latency_s[0] <= latency <= dr.latency_s[1]:
        warn.append(f"latency {1000 * latency:.0f} ms is outside the trained {dr.latency_s} s: retrain")
    if st["rpm_spread"] > 0.08:
        warn.append("motors differ by more than 8% rpm at the same throttle: check props, bearings, ESC calibration")
    for w in warn:
        print("WARNING: " + w)
    print(f"wrote {os.path.join(a.run, 'stand_fit.json')}; fly with: run_quad ... --stand {os.path.join(a.run, 'stand_fit.json')}")
    if a.write_params:
        patch_params({"mass": mass, "motor_tau": sp["tau"], "latency": latency})
        print(f"patched {os.path.normpath(PARAMS_PY)}: mass {mass:.3f}, motor_tau {sp['tau']:.3f}, latency {latency:.3f}")


if __name__ == "__main__":
    main()
