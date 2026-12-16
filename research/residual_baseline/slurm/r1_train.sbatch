#!/bin/bash
#SBATCH --job-name=rb-r1-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R1: residual decoder (mu = leave-one-out type baseline x softplus(read-out) / ln 2), trunk adapters initialised
# from the published ACESO stage-A best, read-out last layer zero-initialised. Validation = original fold 3,
# the same 32 windows / 64 cells per window as E1 (ACESO stage-A best = 0.1561 there); step 0 = baseline alone.
#   MODE=smoke: 4 steps, 4 validation windows (pipeline check). MODE=quick (default): 500 steps, validation every 125.
SITE="$SCRATCH/epione_work/site_r1"
source ./common.sh
MODE="${MODE:-quick}"
EMB="$ACESO_SITE/gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet"
INIT="$ACESO_WEIGHTS/aceso_sparse/decoder_ag_scooby_ft160k_mixed.best.pt"
BACKBONE=alphagenome; EXTRA=()
if [[ $MODE == borzoi ]]; then                     # R1 recipe on the Borzoi trunk (AlphaGenome-vs-Borzoi control)
    BACKBONE=borzoi; INIT="$ACESO_SITE/gse205117/scooby/runs/stage2_ft160k_mixed/last.pt"   # step 40,000, has BN stats
    OUT="$RB_OUT/r1_borzoi"; STEPS=(--max-steps 500 --warmup 50 --eval-every 125 --save-every 125 --val-seqs 32 --auto-resume)
elif [[ $MODE == scooby ]]; then                     # R2: Scooby (RNA-only scVI, refit) + residual, same trunk/recipe as r1_borzoi
    BACKBONE=borzoi; INIT="$ACESO_SITE/gse205117/scooby/runs/stage2_ft160k_mixed/last.pt"
    EMB="$RB_OUT/scvi_refit/scvi_full.parquet"; EXTRA=(--fresh-cellstate)
    OUT="$RB_OUT/r2_scooby_resid"; STEPS=(--max-steps 500 --warmup 50 --eval-every 125 --save-every 125 --val-seqs 32 --auto-resume)
elif [[ $MODE == knn ]]; then                        # R3: kNN prior (30 nearest training-sample cells by ACESO state), Borzoi
    BACKBONE=borzoi; INIT="$ACESO_SITE/gse205117/scooby/runs/stage2_ft160k_mixed/last.pt"; EXTRA=(--prior knn --prior-k 30)
    OUT="$RB_OUT/r3_knn_borzoi"; STEPS=(--max-steps 500 --warmup 50 --eval-every 125 --save-every 125 --val-seqs 32 --auto-resume)
elif [[ $MODE == long ]]; then                       # 2,000 steps (~13 h on L40S): does the gain keep growing?
    OUT="$RB_OUT/r1_long"; STEPS=(--max-steps 2000 --warmup 100 --eval-every 250 --save-every 250 --val-seqs 32 --auto-resume)
elif [[ $MODE == smoke ]]; then
    OUT="$RB_OUT/r1_smoke_${SLURM_JOB_ID}"; STEPS=(--max-steps 4 --accum 2 --warmup 2 --eval-every 4 --val-seqs 4)
else
    OUT="$RB_OUT/r1_quick"; STEPS=(--max-steps 500 --warmup 50 --eval-every 125 --save-every 125 --val-seqs 32 --auto-resume)
fi
mkdir -p "$OUT"; nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 300 > "$OUT/gpu_util.csv" &
UTIL_PID=$!
python -I "$RB_DIR/train_residual_decoder.py" --out "$OUT" --backbone "$BACKBONE" --decoder scooby \
    --embedding "$EMB" --init-from "$INIT" --data-seed 0 --workers 10 "${EXTRA[@]}" "${STEPS[@]}"
kill $UTIL_PID 2>/dev/null || true
grep -E '"val_pearson_log"' "$OUT/train.log" || true
