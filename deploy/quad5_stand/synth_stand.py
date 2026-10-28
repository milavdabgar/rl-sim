"""Synthetic stand run with known truth, to check fit_stand.py before the stand exists.

Plays log_stand.schedule() into a plant: each throttle change reaches the motors after a dead time, each motor's rpm
follows its target with a first-order lag, thrust = k_T rpm^2, motors 3% apart, a 6S pack that sags with current and
drains over the run. The load cell sees the total thrust through a 20 Hz, lightly damped mount and the HX711's
80 Hz sampling with noise, zero drift and an inverted sign; telemetry replies arrive 1-4 ms after each 200 Hz request.

  venv/bin/python -m deploy.quad5_stand.synth_stand --out /tmp/stand_synth && \\
  venv/bin/python -m deploy.quad5_stand.fit_stand /tmp/stand_synth --mass 0.60
"""
import argparse
import json
import os

import numpy as np

from .log_stand import schedule, write_csv

TRUTH = dict(dead_time=0.012, tau_rpm=0.025, k_T=1.5e-8, v_ref_true=24.0, counts_per_n=-21000.0,
             full_thrust_n=15.6, curve_exp=1.9)


def thrust_target(us, v):
    """Total thrust (N) the motors settle at for a throttle and battery voltage."""
    u = np.clip((us - 1000) / 1000, 0, 1)
    return (0.15 + (TRUTH["full_thrust_n"] - 0.15) * u ** TRUTH["curve_exp"]) * (v / TRUTH["v_ref_true"]) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stand_runs/synth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    sched = schedule()
    dt = 1e-4
    t_cmd = np.cumsum([0.0] + [d for d, _, _ in sched])
    t_end = t_cmd[-1]
    n = int(t_end / dt)
    t = np.arange(n) * dt
    seg = np.searchsorted(t_cmd, t - TRUTH["dead_time"], side="right") - 1
    us = np.array([sched[max(0, s)][1] if s < len(sched) else 1000 for s in seg], float)
    share = np.array([1.03, 0.99, 0.98, 1.0]) / 4                    # motor imbalance (thrust share)
    rpm = np.zeros((n, 4))
    v = np.zeros(n)
    soc_drop = 0.0
    r = np.sqrt(thrust_target(1000, 25.0) * share / TRUTH["k_T"])
    for i in range(n):
        T_now = TRUTH["k_T"] * (r ** 2).sum()
        soc_drop += dt * 0.004 * T_now / 6.0                         # pack drains with load
        v[i] = 25.0 - soc_drop - 0.045 * 1.6 * T_now                  # sag: ~1.6 A per newton, 45 mOhm
        target = np.sqrt(thrust_target(us[i], v[i]) * share / TRUTH["k_T"])
        r = r + dt * (target - r) / TRUTH["tau_rpm"]
        rpm[i] = r
    thrust = TRUTH["k_T"] * (rpm ** 2).sum(1)

    # load cell: 20 Hz mount resonance (zeta 0.3), HX711 at 80 Hz, noise, drift, inverted
    wn, z = 2 * np.pi * 20, 0.3
    x, xd, lc_meas = 0.0, 0.0, np.zeros(n)
    for i in range(n):
        xdd = wn ** 2 * (thrust[i] - x) - 2 * z * wn * xd
        xd += dt * xdd
        x += dt * xd
        lc_meas[i] = x
    drift = lambda tt: 0.04 * tt / t_end                              # N
    zero_raw = 81234.0
    to_raw = lambda f, tt: zero_raw + TRUTH["counts_per_n"] * (-(f) + drift(tt))   # weight direction = +N
    t0 = 1000.0                                                       # monotonic clock offset
    lc_t = np.arange(0, t_end, 1 / 80.0) + rng.uniform(0, 1 / 80)
    lc_rows = [(t0 + tt + rng.uniform(0.001, 0.004), round(to_raw(np.interp(tt, t, lc_meas) + rng.normal(0, 0.01), tt)))
               for tt in lc_t]
    tare = [(t0 - 1.5, to_raw(0, 0) + rng.normal(0, 50)), (t0 + t_end + 5, to_raw(0, t_end + 5) + rng.normal(0, 50))]

    fc_rows = []
    for tq in np.arange(0, t_end - 0.01, 1 / 200.0):
        ts = tq + rng.uniform(0.0003, 0.0015)                         # Betaflight's MSP task samples the rpm
        trx = ts + rng.uniform(0.0007, 0.0025)
        i = min(n - 1, int(ts / dt))
        fc_rows.append((t0 + tq, t0 + trx, *(rpm[i] * (1 + rng.normal(0, 0.003, 4))).round(), 0.0,
                        round(v[i], 2)))
    cmd_rows = [(t0 + t_cmd[k] + 0.0002, sched[k][1], sched[k][2]) for k in range(len(sched))]
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "cmd.csv"), ["t", "throttle_us", "phase"], cmd_rows)
    write_csv(os.path.join(a.out, "fc.csv"), ["t_req", "t_rx", "rpm1", "rpm2", "rpm3", "rpm4", "invalid", "vbat"], fc_rows)
    write_csv(os.path.join(a.out, "lc.csv"), ["t", "raw"], lc_rows)
    write_csv(os.path.join(a.out, "tare.csv"), ["t", "raw"], tare)
    json.dump({"counts_per_n": TRUTH["counts_per_n"], "step_lo": 1500, "step_hi": 1750, "rate_hz": 200,
               "mass_kg": 0.60, "note": "synthetic", "truth": TRUTH}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {a.out} ({t_end:.0f} s); true dead time {1000 * TRUTH['dead_time']:.0f} ms, rpm tau "
          f"{1000 * TRUTH['tau_rpm']:.0f} ms, true thrust at {TRUTH['v_ref_true']:g} V: "
          + " ".join(f"{u}:{thrust_target(u, TRUTH['v_ref_true']):.2f}" for u in (1200, 1500, 1750, 2000)))


if __name__ == "__main__":
    main()
