#!/usr/bin/env bash
# Isaac Sim 6.1.0 + Isaac Lab v3.0.0-EA evaluation env (python 3.12). Stable training stays on venv-isaac (5.1).
set -eux
V=/home/milav/code/rl-sim/venv-isaac-6
IL=/home/milav/code/rl-sim/references/IsaacLab-3ea
C=/home/milav/code/rl-sim/venv-isaac-6.constraints.txt
P=$V/bin/python
$P -m pip install --upgrade pip setuptools wheel
# 1) torch with Blackwell (sm_120) kernels: cu130 build
$P -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
$P -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
# 2) Isaac Sim 6.1.0 (torch pinned by constraints)
$P -m pip install "isaacsim[all,extscache]==6.1.0.0" --extra-index-url https://pypi.nvidia.com -c $C
# 3) Isaac Lab source packages (no mimic/teleop: egl-probe/robomimic trap)
for pkg in isaaclab isaaclab_assets isaaclab_physx isaaclab_newton isaaclab_rl isaaclab_tasks isaaclab_visualizers isaaclab_contrib; do
  $P -m pip install -e "$IL/source/$pkg" --no-build-isolation --extra-index-url https://pypi.nvidia.com -c $C
done
$P -m pip install "rsl-rl-lib==5.4.1" -c $C
$P -c "import torch, isaacsim, importlib.metadata as m; print('torch', torch.__version__, 'sm_120' in torch.cuda.get_arch_list()); print('isaacsim', m.version('isaacsim')); print('rsl_rl', m.version('rsl-rl-lib'))"
echo INSTALL-DONE
