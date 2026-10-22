"""Operator console for the real robot: the robot starts limp (DAMP); type a command and Enter.

  python -m deploy.desi_runtime.run_robot results/policies/desi_C329 --calibration calibration.yaml [--log run.npz]

  s            STAND: ramp to the default pose (robot on the gantry)
  p            POLICY (only after a completed STAND); lower the gantry slack once it steps in place
  d            DAMP (any time; also what every fault does)
  r            reset a latched fault (look at why first: it is printed)
  v vx vy wz   velocity command, clipped to the training ranges and rate-limited
  h height     hip-height command for crouch policies [m]
  q            DAMP and quit
"""
import argparse
import queue
import sys
import threading

import numpy as np

from .controller import Controller, Mode
from .spec import load_spec


def _console(q):
    for line in sys.stdin:
        q.put(line.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--log", help="save every tick's observation and action here on exit")
    a = ap.parse_args()
    spec = load_spec(a.policy)
    from .backends.hardware import HardwareBackend
    from .imu_bno085 import Bno085
    backend = HardwareBackend(spec, a.calibration, imu=Bno085())
    ctl = Controller(spec, backend)
    cmds, stop, log = queue.Queue(), threading.Event(), {"obs": [], "action": [], "mode": []}
    threading.Thread(target=_console, args=(cmds,), daemon=True).start()
    last_fault = None

    def on_tick(k, info, c):
        nonlocal last_fault
        if c.fault != last_fault:
            print(f"[fault] {c.fault}" if c.fault else "[fault cleared]", flush=True)
            last_fault = c.fault
        if a.log and c.mode == Mode.POLICY and c.last_obs is not None:
            log["obs"].append(c.last_obs); log["action"].append(c.last_action.copy()); log["mode"].append(c.mode.value)
        while not cmds.empty():
            w = cmds.get()
            try:
                if not w:
                    continue
                if w[0] == "s":
                    c.request(Mode.STAND)
                elif w[0] == "p":
                    c.request(Mode.POLICY)
                elif w[0] == "d":
                    c.request(Mode.DAMP)
                elif w[0] == "r":
                    c.reset_fault()
                elif w[0] == "v":
                    c.set_command(*map(float, w[1:4]))
                elif w[0] == "h":
                    c.task.hip_height = float(w[1])
                elif w[0] == "q":
                    c.request(Mode.DAMP)
                    stop.set()
                print(f"[{c.mode.name}] cmd={np.round(c.task.vel_cmd, 2)}", flush=True)
            except (RuntimeError, ValueError, IndexError) as e:
                print(f"refused: {e}", flush=True)
        if stop.is_set():
            raise KeyboardInterrupt

    try:
        ctl.run(seconds=24 * 3600, on_tick=on_tick)
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
        if a.log:
            np.savez(a.log, **{k: np.array(v) for k, v in log.items()})


if __name__ == "__main__":
    main()
