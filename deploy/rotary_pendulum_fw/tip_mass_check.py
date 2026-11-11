"""How far may the printed pendulum stray from the reference's 14 g / 51 mm before the deployed policy stops working?

The reference seals a UK 2p coin (7.12 g, 25.91 x 2.03 mm) in a pocket centred 64 mm from the pivot (located in
references/rotary-inverted-pendulum/meshes/pendulum.stl). The printed body is then 6.88 g with its centroid at 37.6 mm
(uniform-density mesh), which with the coin gives the URDF's 51 mm COM. A substitute disc changes mass, COM and inertia
together; this sweeps the substitute's mass and runs the world-model policy (host.BeliefPolicy) from hanging in the sim.

  venv/bin/python -m deploy.rotary_pendulum_fw.tip_mass_check                    # sweep substitute mass
  venv/bin/python -m deploy.rotary_pendulum_fw.tip_mass_check --measured 0.0141 0.050   # weighed mass (kg), balance point (m)
With --measured, the inertia is estimated by keeping the URDF's radius of gyration about the COM (check it with a
free-swing period if the result is marginal: I_pivot = m g d / omega^2).
"""
import argparse
import math

import numpy as np

import rlsim.rotary_pendulum_env as pe
from deploy.rotary_pendulum_fw.host import BeliefPolicy

BODY_KG, BODY_COM_M = 0.014 - 0.00712, 0.03763
POCKET_M, COIN_R_M = 0.064, 0.025910 / 2
I_PIVOT_NOMINAL = pe.PENDULUM_MASS_KG * pe.PENDULUM_COM_M ** 2 + pe.PENDULUM_I_COM_SWING_KG_M2
I_BODY_PIVOT = I_PIVOT_NOMINAL - 0.00712 * (POCKET_M ** 2 + COIN_R_M ** 2 / 4)


def with_tip(tip_kg, tip_r_m=COIN_R_M):
    """Pendulum mass, COM, inertia about the COM with a disc of tip_kg in the coin pocket."""
    m = BODY_KG + tip_kg
    d = (BODY_KG * BODY_COM_M + tip_kg * POCKET_M) / m
    i_pivot = I_BODY_PIVOT + tip_kg * (POCKET_M ** 2 + tip_r_m ** 2 / 4)
    return m, d, i_pivot - m * d ** 2


def measured(m, d):
    k2 = pe.PENDULUM_I_COM_SWING_KG_M2 / pe.PENDULUM_MASS_KG       # keep the reference's radius of gyration
    return m, d, m * k2


def success_rate(m, d, i_com, policy, seeds=20, seconds=8.0):
    pe.PENDULUM_MASS_KG = m                     # module constant read by build_mjcf
    try:
        ok = 0
        for s in range(seeds):
            env = pe.RotaryInvertedPendulumEnv(pendulum_com_m=d, pendulum_i_com_swing=i_com)
            o, _ = env.reset(seed=500 + s)
            env.data.qvel[:] = 0.0
            o = env._get_obs()
            policy.reset()
            ups = []
            for _ in range(int(seconds / pe.CONTROL_DT)):
                o, *_, info = env.step([policy(o)])
                ups.append(info["upright"])
            ok += all(ups[-150:])
        return ok / seeds
    finally:
        pe.PENDULUM_MASS_KG = 0.014


def omega(m, d, i_com):
    return math.sqrt(m * pe.GRAVITY * d / (i_com + m * d * d))


def pick_for_measured(mass_kg, com_m, seeds):
    from deploy.rotary_pendulum_fw.host import POLICY, POLICY_TIP, POLICY_TIP_HEAVY
    m, d, i = measured(mass_kg, com_m)
    print(f"measured pendulum: {1000 * m:.2f} g, COM {1000 * d:.1f} mm from the pivot ({seeds} seeds each)")
    best = None
    for p in (POLICY, POLICY_TIP, POLICY_TIP_HEAVY):     # ties go to the earlier (more tested) policy
        r = success_rate(m, d, i, BeliefPolicy(policy=p), seeds)
        print(f"  {p:48s} swing-up+hold {100 * r:4.0f}%", flush=True)
        if best is None or r > best[1]:
            best = (p, r)
    p, r = best
    flag = "" if p == POLICY else f" --policy {p}"
    print(f"use: venv/bin/python -m deploy.rotary_pendulum_fw.host run --seconds 10 --log run1.csv{flag}")
    if r < 0.9:
        print(f"warning: best is {100 * r:.0f}%; re-check the weighing, or change the tip disc towards 6-9 g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", nargs=2, type=float, metavar=("MASS_KG", "COM_M"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--policy", default=None, help="SAC zip (default: the deployed one in host.py)")
    a = ap.parse_args()
    if a.measured and not a.policy:     # the lab step: try every shipped policy on the weighed pendulum, name the one to use
        return pick_for_measured(*a.measured, a.seeds)
    pol = BeliefPolicy(policy=a.policy) if a.policy else BeliefPolicy()
    cases = ([("measured", *measured(*a.measured))] if a.measured else
             [(f"tip {1000 * t:.1f} g", *with_tip(t)) for t in (0.0, 0.003, 0.004, 0.005, 0.006, 0.00712, 0.008, 0.009,
                                                                0.011, 0.012, 0.013, 0.015, 0.017, 0.020)])
    w0 = omega(pe.PENDULUM_MASS_KG, pe.PENDULUM_COM_M, pe.PENDULUM_I_COM_SWING_KG_M2)
    print(f"{'case':12s} {'mass g':>7s} {'COM mm':>7s} {'omega/omega0':>12s} {'swing-up+hold':>14s}")
    for name, m, d, i in cases:
        r = success_rate(m, d, i, pol, a.seeds)
        print(f"{name:12s} {1000 * m:7.2f} {1000 * d:7.1f} {omega(m, d, i) / w0:12.3f} {100 * r:13.0f}%", flush=True)


if __name__ == "__main__":
    main()
