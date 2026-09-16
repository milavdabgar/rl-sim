#!/bin/bash
set -e

VENV_PYTHON="/home/milav/code/rl-sim/venv-isaac/bin/python"
cd /home/milav/code/rl-sim/experiments/campaign

echo "================================================="
echo " Starting Overnight ACT Hyperparameter Sweep"
echo "================================================="

# 1. Sweep Pick-and-Place ACT parameters
echo "[1] Sweeping Pick-and-Place ACT models..."
for hist in 10 20; do
    for chunk in 15 25; do
        out_model="demos/pickplace_act_h${hist}_c${chunk}.pt"
        echo " -> Training Pick-and-Place: hist=${hist} chunk=${chunk}"
        $VENV_PYTHON train_act_pickplace.py \
            --history_len $hist \
            --chunk_size $chunk \
            --epochs 300 \
            --out $out_model >> overnight_sweep.log 2>&1
    done
done

# 2. Massive Jump Data Collection
echo "[2] Collecting 10,000 Jump Demonstrations..."
$VENV_PYTHON collect_jump_demos.py --demos 10000 --out_dir demos/jump_ainex_massive >> overnight_sweep.log 2>&1

# 3. Sweep Jump ACT parameters on massive dataset
echo "[3] Sweeping Jump ACT models..."
for hist in 10 20; do
    for chunk in 15 25; do
        out_model="demos/jump_act_h${hist}_c${chunk}.pt"
        echo " -> Training Jump: hist=${hist} chunk=${chunk}"
        $VENV_PYTHON train_act_jump.py \
            --demo_dir demos/jump_ainex_massive \
            --history_len $hist \
            --chunk_size $chunk \
            --epochs 250 \
            --out $out_model >> overnight_sweep.log 2>&1
    done
done

echo "================================================="
echo " Overnight Sweep Complete!"
echo "================================================="
