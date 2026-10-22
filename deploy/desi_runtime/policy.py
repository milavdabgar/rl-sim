"""ONNX policy wrapper: one deterministic forward pass per control tick on the CPU (~6 us for the 256-128-128 MLP)."""
import numpy as np
import onnxruntime as ort


class OnnxPolicy:
    def __init__(self, path, threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        self.input_name, self.obs_dim, self.action_dim = inp.name, inp.shape[1], out.shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: obs.reshape(1, -1).astype(np.float32)})[0][0]
