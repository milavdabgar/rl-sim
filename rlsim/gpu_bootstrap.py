"""
Ensures torch's ROCm/HIP backend can actually run GPU tensor ops on this machine.

torch.cuda.is_available() and device queries work fine without this, but real
GPU ops (e.g. `x.to('cuda')`) fail with `HIP error: invalid argument`. Root
cause: PyTorch's bundled/linked LLVM symbols collide with libamd_comgr.so's
LLVM usage when JIT-compiling HIP blit kernels, breaking AMDGPU backend
registration. Forcing the system LLVM to load first fixes it.

Call ensure_gpu_preload() as the very first thing in any script that will
touch CUDA/HIP tensors, before `import torch`. If the preload isn't already
active, it re-execs the current process with it set.
"""

import os
import sys

_LIBLLVM = "/usr/lib/x86_64-linux-gnu/libLLVM.so.21.1"


def ensure_gpu_preload():
    preload = os.environ.get("LD_PRELOAD", "")
    if _LIBLLVM in preload.split(":"):
        return
    if not os.path.exists(_LIBLLVM):
        raise RuntimeError(
            f"Expected system LLVM at {_LIBLLVM} for the AMD GPU HIP fix, "
            "but it's not there. Check `ls /usr/lib/x86_64-linux-gnu/libLLVM.so*` "
            "and update rlsim/gpu_bootstrap.py if the version changed."
        )
    new_preload = f"{_LIBLLVM}:{preload}" if preload else _LIBLLVM
    env = dict(os.environ)
    env["LD_PRELOAD"] = new_preload
    # sys.orig_argv (3.10+) preserves flags like -c/-m that sys.argv drops.
    # execve needs a resolvable path for the program itself; argv[0] may be
    # an unqualified name like "python" so use sys.executable for that part.
    argv = getattr(sys, "orig_argv", None) or [sys.executable] + sys.argv
    os.execve(sys.executable, argv, env)
