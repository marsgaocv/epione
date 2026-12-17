#!/bin/bash
#SBATCH --job-name=rb-ctx-abl
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=../../../../logs/%x.%A_%a.out
# C1 context ablation (does the trunk use long-range sequence context?): Borzoi R1 (residual) and plain Borzoi,
# input restricted to the target (flank0) or to 16 kb blocks +/- 2/8/32 kb (tile:512:<margin>).
source ./common.sh
CTXS=(flank0 tile:512:32768 tile:512:8192 tile:512:2048)
TAGS=(flank0 m32k m8k m2k)
i=$((SLURM_ARRAY_TASK_ID % 4)); m=$((SLURM_ARRAY_TASK_ID / 4))
if [ $m -eq 0 ]; then
  python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r1_borzoi/best.pt" --name "c1_r1bz_${TAGS[$i]}" --residual --ctx "${CTXS[$i]}"
else
  python -I "$RB_DIR/predict_tierb.py" --ckpt "$ACESO_SITE/gse205117/scooby/runs/stage2_ft160k_mixed/last.pt" --name "c1_bz_${TAGS[$i]}" --ctx "${CTXS[$i]}"
fi
