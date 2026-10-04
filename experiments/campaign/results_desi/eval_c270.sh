#!/bin/bash
# Evening eval C251-C254: Isaac 5.1 rollout -> MuJoCo video + gait metrics
C=$HOME/code/rl-sim/experiments/campaign; R=$C/results_desi/rollouts; V=$HOME/code/rl-sim/results/videos/desi
export ISAACLAB_DIR=$HOME/code/rl-sim/references/IsaacLab REGISTER_MODULE=bhl_register LD_LIBRARY_PATH=$HOME/code/rl-sim/compat-libs
cd $C
while read ID TASK VX; do
  D=$(ls -d logs/rsl_rl/*/*_$ID | tail -1); CK=$(ls $D/model_*.pt | sort -V | tail -1)
  OUT=$R/${ID}_vx$VX.npz
  [ -f $OUT ] || timeout 900 $HOME/code/rl-sim/venv-isaac/bin/python rollout_log.py --task $TASK --checkpoint $CK --vx $VX --seconds 12 --out $OUT > $R/${ID}_vx$VX.log 2>&1
  case $TASK in *Humanoid*) MJ=bhl_scene.xml;; *) MJ=bhl_biped_scene.xml;; esac
  (cd results_desi/mjcf && $HOME/code/rl-sim/venv/bin/python $C/render_mujoco_replay.py --mjcf $MJ --rollout $OUT --out $V/desi_${ID}_vx$VX.mp4 --title "$ID $TASK vx=$VX" >/dev/null 2>&1)
  echo "== $ID $TASK vx=$VX"; (cd results_desi/mjcf && $HOME/code/rl-sim/venv/bin/python $C/gait_metrics.py --mjcf $MJ $OUT 2>&1 | tail -3)
done <<'L'
C270 Velocity-DesiLite-Humanoid-8108S-v0 1.2
C274 Velocity-DesiLite-Humanoid-8108S-v0 1.2
C271 Velocity-DesiLite-Humanoid-8108S-v0 0.4
C269 Velocity-DesiLite-Humanoid-8108S-HeightCmd-v0 0.0
L
