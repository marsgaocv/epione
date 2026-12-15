#!/bin/bash
#SBATCH --job-name=aceso-eval
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# TEMPLATE: validation metrics (fold 4, val_pearson_log / per_cell / spec_r) of any scooby-decoder checkpoint with
# the unmodified reference script: --init-from CKPT, lr 0, one no-op step, then validation.
#   sbatch --export=ALL,CKPT=/path/to/best.pt,VAL_SEQS=32 eval.sbatch
# Test-fold (fold 3) evaluation needs a dedicated eval script (the trainer only validates on fold 4): next phase.
source ./common.sh
: "${CKPT:?set CKPT}"; VAL_SEQS="${VAL_SEQS:-32}"
OUT="$ACESO_RUNS/eval_$(basename "$(dirname "$CKPT")")_$(basename "$CKPT" .pt)_${SLURM_JOB_ID}"
python -I -u -W ignore "${TRAINER:-$REF}" --out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" \
    --init-from "$CKPT" --lr 0 --cellstate-lr 0 --warmup 1 --max-steps 1 --accum 1 --eval-every 1 \
    --val-seqs "$VAL_SEQS" --data-seed 0 --workers 4
grep val_pearson "$OUT/train.log" | tail -1
