#!/usr/bin/env python3
"""Export an rsl_rl actor (deterministic mean action) to ONNX for the robot, check it matches torch, time it on CPU.

  export_onnx.py C335 [C329 ...]   -> results/policies/desi_<ID>.onnx (+ .json with obs/action sizes and source)

No observation normalizer is used by these runs (empirical_normalization: false), so the ONNX graph is just the MLP.
The .json also carries the deployment spec read from the run's params/env.yaml (observation terms in order, joint
order, default pose, action scale, PD gains, effort limits, command ranges, task constants), which the robot-side
runtime (deploy/desi_runtime) loads instead of hard-coding any of it.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

C = Path(__file__).resolve().parent
OUT = C.parents[1] / "results/policies"


def actor_from_ckpt(run_dir):
    ck = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]
    agent = yaml.safe_load((run_dir / "params/agent.yaml").read_text())
    assert not agent.get("empirical_normalization") and not agent["policy"].get("actor_obs_normalization")
    assert agent["policy"]["activation"] == "elu"
    sd = torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"]
    w = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.")})
    layers = []
    for i, idx in enumerate(w):
        lin = nn.Linear(sd[f"actor.{idx}.weight"].shape[1], sd[f"actor.{idx}.weight"].shape[0])
        lin.weight.data, lin.bias.data = sd[f"actor.{idx}.weight"], sd[f"actor.{idx}.bias"]
        layers += [lin] + ([nn.ELU()] if i < len(w) - 1 else [])
    return nn.Sequential(*layers).eval(), ck


def _yaml_load(path):
    class L(yaml.SafeLoader):
        pass
    L.add_multi_constructor("", lambda l, s, n: l.construct_mapping(n) if isinstance(n, yaml.MappingNode)
                            else l.construct_sequence(n) if isinstance(n, yaml.SequenceNode) else l.construct_scalar(n))
    return yaml.load(path.read_text(), Loader=L)


def deploy_spec(run_dir):
    """Everything the robot needs to rebuild the training observation and apply the action like the env did."""
    sys.path.insert(0, str(C))
    import bhl_register as b   # module constants only (no Isaac import at module level)

    e = _yaml_load(run_dir / "params/env.yaml")
    act = e["actions"]["joint_pos"]
    joints = list(act["joint_names"])
    assert act.get("use_default_offset") and act.get("preserve_order"), act
    pd = {k: [None] * len(joints) for k in ("kp", "kd", "effort", "armature")}
    for a in e["scene"]["robot"]["actuators"].values():
        for i, j in enumerate(joints):
            if any(re.fullmatch(x, j) for x in a["joint_names_expr"]):
                for k, src in (("kp", "stiffness"), ("kd", "damping"), ("effort", "effort_limit"), ("armature", "armature")):
                    pd[k][i] = float(a[src])
    assert all(v is not None for vals in pd.values() for v in vals), pd
    init = e["scene"]["robot"]["init_state"]["joint_pos"]
    default = [float(next(v for k, v in init.items() if re.fullmatch(k, j))) for j in joints]
    terms = []
    for name, t in e["observations"]["policy"].items():
        if not isinstance(t, dict):
            continue
        assert t.get("scale") is None and t.get("clip") is None and not t.get("history_length"), (name, t)
        jn = ((t.get("params") or {}).get("asset_cfg") or {}).get("joint_names")
        assert jn is None or list(jn) == joints, name
        terms.append({"name": name, "func": t["func"].split(":")[-1]})
    vc = e["commands"]["base_velocity"]["ranges"]
    return {
        "joint_names": joints, "default_joint_pos": default, "action_scale": float(act["scale"]),
        "train_max_delay_substeps": act.get("max_delay_substeps", 0),
        "joint_kp": pd["kp"], "joint_kd": pd["kd"], "effort_limit": pd["effort"], "armature": pd["armature"],
        "physics_dt": float(e["sim"]["dt"]), "decimation": int(e["decimation"]),
        "obs_terms": terms,
        "command_ranges": {k: vc[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
        "constants": {"height_cmd": {"min": b.H_MIN, "max": b.H_MAX, "center": 0.40, "gain": 5.0},
                      "reach_cmd": {"lo": list(b.R_LO), "hi": list(b.R_HI), "gain": 5.0},
                      "touch": {"t_lo": list(b.T_LO), "t_hi": list(b.T_HI), "goto_gain": 1.5, "goto_deadband": 0.04}},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for rid in sys.argv[1:]:
        run_dir = sorted(C.glob(f"logs/rsl_rl/*/*_{rid}"))[-1]
        net, ck = actor_from_ckpt(run_dir)
        n_obs, n_act = net[0].in_features, net[-1].out_features
        path = OUT / f"desi_{rid}.onnx"
        torch.onnx.export(net, torch.zeros(1, n_obs), path, input_names=["obs"], output_names=["actions"],
                          dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=17)
        x = torch.randn(64, n_obs)
        msg = ""
        try:
            import onnxruntime as ort
            s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            err = np.abs(s.run(None, {"obs": x.numpy()})[0] - net(x).detach().numpy()).max()
            one = x[:1].numpy()
            for _ in range(50):
                s.run(None, {"obs": one})
            t = time.perf_counter()
            for _ in range(2000):
                s.run(None, {"obs": one})
            msg = f"max|onnx-torch|={err:.2e} cpu_latency={1e6 * (time.perf_counter() - t) / 2000:.0f}us"
        except ImportError:
            msg = "onnxruntime not installed: graph exported but not verified"
        (OUT / f"desi_{rid}.json").write_text(json.dumps({
            "run": rid, "checkpoint": str(ck.relative_to(C)), "obs_dim": n_obs, "action_dim": n_act,
            "control_hz": 25, "output": "joint position offsets (scaled, as in the training env's action term)",
            "check": msg, "deploy": deploy_spec(run_dir)}, indent=2) + "\n")
        print(f"{rid}: {path} obs={n_obs} act={n_act} {msg}")


if __name__ == "__main__":
    main()
