#!/bin/bash
# Auto visual check (2026-10-05): for every newly finished Desi humanoid run, roll out the final policy, render a
# MuJoCo replay video, compute gait metrics and a 12-frame contact sheet, so no run is judged on reward alone.
# Output: results/videos/desi/desi_<ID>_vx<V>.mp4, results_desi/sheets/<ID>_vx<V>.jpg, results_desi/auto_eval.tsv
C=$HOME/code/rl-sim/experiments/campaign; R=$C/results_desi/rollouts; V=$HOME/code/rl-sim/results/videos/desi
SH=$C/results_desi/sheets; OUT=$C/results_desi/auto_eval.tsv; mkdir -p $SH
export ISAACLAB_DIR=$HOME/code/rl-sim/references/IsaacLab REGISTER_MODULE=bhl_register LD_LIBRARY_PATH=$HOME/code/rl-sim/compat-libs
exec 9>$C/results_desi/.auto_eval.lock; flock -n 9 || exit 0
cd $C
grep -E "Humanoid-8108S|Biped-8108DR" curriculum_queue.tsv | cut -f1,3,9 | while IFS=$'\t' read ID TASK EXTRA; do
  grep -qx "$ID" state/curriculum_done.txt || continue
  grep -q "^$ID	" $OUT 2>/dev/null && continue
  case "$TASK" in *HeightCmd*|*CrouchReach*|*Touch*) VX=0.0;; *) VX=0.4;; esac
  [[ "$EXTRA" == *"lin_vel_x=[-0.5,1."* ]] && VX=1.2
  D=$(ls -d logs/rsl_rl/*/*_$ID 2>/dev/null | tail -1); CK=$(ls $D/model_*.pt 2>/dev/null | sort -V | tail -1)
  [ -n "$CK" ] || continue
  NPZ=$R/${ID}_vx$VX.npz; MP4=$V/desi_${ID}_vx$VX.mp4
  SCENE=bhl_scene.xml; [[ "$TASK" == *Biped* ]] && SCENE=bhl_biped_scene.xml    # 2026-11-05: legs-only C394
  OV=""; [[ "$TASK" == *HeightCmdCurr* || "$TASK" == *CrouchReach* ]] && OV="desi_h_ramp_steps=0"   # eval: full height range, not curriculum step 0
  [ -f $NPZ ] || timeout 900 $HOME/code/rl-sim/venv-isaac/bin/python rollout_log.py --task $TASK --checkpoint $CK --vx $VX --seconds 16 --out $NPZ $OV > $R/${ID}_vx$VX.log 2>&1
  (cd results_desi/mjcf && $HOME/code/rl-sim/venv/bin/python $C/render_mujoco_replay.py --mjcf $SCENE --rollout $NPZ --out $MP4 --title "$ID vx=$VX" >/dev/null 2>&1)
  ffmpeg -loglevel error -y -i $MP4 -vf "fps=1,scale=320:-1,tile=6x2" -frames:v 1 $SH/${ID}_vx$VX.jpg
  M=$(cd results_desi/mjcf && $HOME/code/rl-sim/venv/bin/python $C/gait_metrics.py --mjcf $SCENE $NPZ 2>/dev/null | python3 -c "import json,sys; d=list(json.load(sys.stdin).values())[0]; print(' '.join(f'{k}={d[k]}' for k in ('speed','tilt_rms','hip_range','clearance_cm','flight','step_hz','stance_w')))" 2>/dev/null)
  [[ "$TASK" == *Reach* ]] && M="$M $(cd results_desi/mjcf && $HOME/code/rl-sim/venv/bin/python $C/results_desi/reach_metrics.py bhl_scene.xml $NPZ 2>/dev/null)"
  [[ "$TASK" == *Touch* ]] && M="$M $($HOME/code/rl-sim/venv/bin/python $C/results_desi/touch_metrics.py $NPZ 2>/dev/null)"
  # 2026-10-22: the generalist is filmed standing (vx=0) and C330-C342 had stopped walking unnoticed: also measure the
  # speed it reaches at a 0.4 m/s command (curriculum_run_one.sh WARM rejects walk_speed < 0.2)
  if [[ "$TASK" == *CrouchReach* ]]; then
    WNPZ=$R/${ID}_walk0.4.npz
    [ -f $WNPZ ] || timeout 900 $HOME/code/rl-sim/venv-isaac/bin/python rollout_log.py --task $TASK --checkpoint $CK --vx 0.4 --seconds 10 --out $WNPZ $OV > $R/${ID}_walk0.4.log 2>&1
    WS=$($HOME/code/rl-sim/venv/bin/python -c "import numpy as np; d=np.load('$WNPZ'); p=d['root_pos'][:, :2]; t=d['t']; print(round(float(np.linalg.norm(p[-1]-p[50])/(t[-1]-t[50])), 3))" 2>/dev/null)
    M="$M walk_speed=${WS:-NA} $($HOME/code/rl-sim/venv/bin/python $C/results_desi/yaw_metrics.py $WNPZ walk_ 2>/dev/null)"
  fi
  M="$M $($HOME/code/rl-sim/venv/bin/python $C/results_desi/yaw_metrics.py $NPZ 2>/dev/null)"
  # 2026-10-17: deterministic fall rate over 256 envs (training's Episode_Termination includes PPO action noise:
  # C321 trained at 34% "falls" but falls 7.2% with mean actions)
  EF=$(timeout 1800 $HOME/code/rl-sim/venv-isaac/bin/python eval_falls.py --task $TASK --checkpoint $CK --num_envs 256 --seconds 25 $OV 2>/dev/null | grep -oE "fall_rate=\S+( contact_frac=\S+ box_off_table_frac=\S+)?" | sed 's/^fall_rate/det_fall_rate/')
  M="$M ${EF:-det_fall_rate=NA}"
  printf '%s\t%s\tvx=%s\t%s\n' "$ID" "$TASK" "$VX" "${M:-RENDER_FAILED}" >> $OUT
done
