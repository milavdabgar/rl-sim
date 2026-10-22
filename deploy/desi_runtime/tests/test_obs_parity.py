"""Rebuild every recorded Isaac observation with the runtime's ObsBuilder and run the ONNX policy on it.

  venv/bin/python -m deploy.desi_runtime.tests.test_obs_parity dump.npz results/policies/desi_<ID>

Passes when the rebuilt obs matches the env's within float tolerance term by term, and ONNX(obs) matches the
action Isaac's torch policy produced. The dump comes from experiments/campaign/obs_parity_dump.py.
"""
import sys

import numpy as np

from ..obs import ObsBuilder, RobotState, TaskInputs
from ..policy import OnnxPolicy
from ..spec import load_spec


def check(dump_path, policy_path, tol_obs=1e-4, tol_act=1e-3):
    d = np.load(dump_path, allow_pickle=True)
    spec = load_spec(policy_path)
    assert list(d["joint_names"]) == spec.joint_names, "joint order differs between env and spec"
    b, pol = ObsBuilder(spec), OnnxPolicy(spec.onnx_path)
    worst = {f: 0.0 for f in spec.term_funcs}
    worst_act = 0.0
    for t in range(len(d["obs"])):
        spec.default_joint_pos = d["default_q"][t]        # Isaac randomises the default pose per env at startup
        s = RobotState(q=d["q"][t], qd=d["qd"][t], quat_wxyz=d["quat_wxyz"][t], gyro=d["gyro"][t])
        task = TaskInputs(vel_cmd=d["vel_cmd"][t], hip_height=float(d["height_cmd"][t]), reach_target=d["reach_cmd"][t])
        if "box_rel_shoulder" in d:
            task.box_rel_shoulder, task.table_yaw_rel = d["box_rel_shoulder"][t], float(d["table_yaw_rel"][t])
        last = d["action"][t]                              # obs after env.step(a) holds a as last_action
        o = b.build(s, task, last)
        for f, sl in b.slices.items():
            worst[f] = max(worst[f], float(np.abs(o[sl] - d["obs"][t][sl]).max()))
        if t + 1 < len(d["obs"]):
            worst_act = max(worst_act, float(np.abs(pol(d["obs"][t]) - d["action"][t + 1]).max()))
    ok = all(v <= tol_obs for v in worst.values()) and worst_act <= tol_act
    for f, v in worst.items():
        print(f"  {f:22s} max|runtime - isaac| = {v:.2e}")
    print(f"  {'onnx vs torch action':22s} max diff = {worst_act:.2e}")
    print(f"{spec.run}: {'PASS' if ok else 'FAIL'} over {len(d['obs'])} steps")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1], sys.argv[2]) else 1)
