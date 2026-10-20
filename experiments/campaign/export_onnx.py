#!/usr/bin/env python3
"""Export an rsl_rl actor (deterministic mean action) to ONNX for the robot, check it matches torch, time it on CPU.

  export_onnx.py C335 [C329 ...]   -> results/policies/desi_<ID>.onnx (+ .json with obs/action sizes and source)

No observation normalizer is used by these runs (empirical_normalization: false), so the ONNX graph is just the MLP.
"""
import json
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
            "check": msg}, indent=2) + "\n")
        print(f"{rid}: {path} obs={n_obs} act={n_act} {msg}")


if __name__ == "__main__":
    main()
