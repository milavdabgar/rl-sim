#!/bin/bash
# Two steps to get the Pi Zero 2 W ready for run_quad. Nothing here needs the quad.
#
#   On the PC, with the Pi on the network (Raspberry Pi OS Lite 64-bit, SSH enabled in Raspberry Pi Imager):
#     deploy/quad5_runtime/pi_setup.sh push pi@quadpi.local      # copies the runtime + every policy run_quad can pick
#   Then on the Pi:
#     ~/quad/deploy/quad5_runtime/pi_setup.sh pi                 # UART, Python packages; reboots once
#     cd ~/quad && venv/bin/python -m deploy.quad5_runtime.tests.test_units
#
# The UART: GPIO14 (TX) -> FC RX, GPIO15 (RX) <- FC TX, GND to GND. /dev/serial0 must be the PL011 UART (the mini UART's
# clock follows the CPU frequency and is not reliable at 921600), so Bluetooth is moved off it and the serial console
# that Raspberry Pi OS puts on it is turned off.
set -euo pipefail
case "${1:-}" in
push)
  HOST=${2:?usage: pi_setup.sh push user@host}
  cd "$(dirname "$0")/../.."
  FILES=(deploy/__init__.py deploy/quad5_runtime/*.py deploy/quad5_runtime/pi_setup.sh deploy/quad5_runtime/tests
         rlsim/__init__.py rlsim/quad5/__init__.py rlsim/quad5/obs_np.py rlsim/quad5/params.py rlsim/quad5/sim2sim_mujoco.py)
  # The policies run_quad can pick, read from its POLICY_BY_LATENCY table, so this list cannot drift from it
  # (2026-11-10: it still named Q021 after Q048 took the 45-70 ms slot, so that slot had no file on the Pi).
  POLS=$(awk '/^POLICY_BY_LATENCY = \[/,/\)\]/' deploy/quad5_runtime/run_quad.py | grep -oE 'results/policies/quad5_Q[0-9]+')
  [ -n "$POLS" ] || { echo "no policies found in run_quad.py POLICY_BY_LATENCY"; exit 1; }
  for q in $POLS; do
    for f in $q.onnx $q.json; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; FILES+=("$f"); done
  done
  echo "policies: $(echo $POLS | tr ' ' '\n' | sed 's|.*/quad5_||' | tr '\n' ' ')"
  tar czf - --exclude=__pycache__ "${FILES[@]}" | ssh "$HOST" 'mkdir -p ~/quad && tar xzf - -C ~/quad'
  echo "copied to $HOST:~/quad; stand_fit.json goes there too once the stand has been run"
  ;;
pi)
  CFG=/boot/firmware/config.txt; [ -f "$CFG" ] || CFG=/boot/config.txt
  grep -q '^enable_uart=1' "$CFG" || echo 'enable_uart=1' | sudo tee -a "$CFG"
  grep -q '^dtoverlay=disable-bt' "$CFG" || echo 'dtoverlay=disable-bt' | sudo tee -a "$CFG"
  sudo systemctl disable --now hciuart 2>/dev/null || true
  sudo raspi-config nonint do_serial_cons 1            # no login console on the UART
  sudo raspi-config nonint do_serial_hw 0              # UART hardware on
  sudo apt-get install -y python3-venv
  cd ~/quad
  python3 -m venv venv
  venv/bin/pip install --upgrade pip
  venv/bin/pip install numpy onnxruntime pyserial mujoco
  venv/bin/python - <<'PY'
import onnxruntime as ort, numpy as np, time
s = ort.InferenceSession("results/policies/quad5_Q003.onnx", providers=["CPUExecutionProvider"])
i = s.get_inputs()[0]; x = np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
t = time.perf_counter(); [s.run(None, {i.name: x}) for _ in range(500)]
print(f"policy inference {1000 * (time.perf_counter() - t) / 500:.2f} ms per step (budget 20 ms)")
PY
  echo "rebooting so the UART change takes effect; afterwards /dev/serial0 -> ttyAMA0:"
  sudo reboot
  ;;
*)
  sed -n 2,12p "$0"; exit 1
  ;;
esac
