"""fit_stand.py against a synthetic run with known truth:  venv/bin/python -m deploy.quad5_stand.tests.test_fit"""
import subprocess
import sys
import tempfile

import numpy as np

from deploy.quad5_runtime.mapping import FcConfig
from ..fit_stand import fit_static, fit_steps, load, segments
from ..synth_stand import TRUTH, thrust_target


def test_fit_recovers_truth():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "deploy.quad5_stand.synth_stand", "--out", d], check=True,
                       stdout=subprocess.DEVNULL)
        cmd, fc, lc, tare, meta = load(d)
    segs = segments(cmd, fc["t_rx"][-1])
    st = fit_static(segs, fc, lc, tare, meta["counts_per_n"], FcConfig().v_ref)
    us = np.array(st["throttle_us"])
    true = thrust_target(us, FcConfig().v_ref)
    assert np.max(np.abs(np.array(st["thrust_n"]) - true)[us >= 1100]) < 0.05, st["thrust_n"]
    assert abs(st["k_T"] / TRUTH["k_T"] - 1) < 0.02
    sp = fit_steps(segs, fc, st["k_T"])
    assert sp["n_steps"] == 40
    assert abs(sp["dead_time"] - TRUTH["dead_time"]) < 0.002, sp
    assert abs(sp["tau"] - TRUTH["tau_rpm"]) < 0.004, sp


if __name__ == "__main__":
    test_fit_recovers_truth()
    print("ok")
