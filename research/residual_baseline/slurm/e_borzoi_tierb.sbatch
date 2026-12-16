#!/bin/bash
#SBATCH --job-name=rb-borzoi-tierb
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# AlphaGenome-vs-Borzoi control, tier b: the Borzoi decoder R1 started from (bz_full, plain read-out) and R1 on Borzoi.
source ./common.sh
python -I "$RB_DIR/predict_tierb.py" --ckpt "$ACESO_SITE/gse205117/scooby/runs/stage2_ft160k_mixed/last.pt" --name bz_full
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r1_borzoi/best.pt" --name r1_borzoi --residual
