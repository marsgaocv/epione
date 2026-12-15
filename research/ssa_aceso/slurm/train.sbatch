#!/bin/bash
#SBATCH --job-name=aceso-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# TEMPLATE (expensive: the published stage-A run is 43,760 steps at ~5 s/step => more than one 2-day job).
# ACESO-sparse decoder stage A (training doc 1.5), resumable: last.pt is written atomically at every eval, and
# --auto-resume continues from it (and exits at once if DONE exists). Run longer than 2 days as a dependency
# chain submitted up front, e.g.:
#   j1=$(sbatch --parsable --export=ALL,RUN=ag_scooby_base train.sbatch)
#   sbatch --dependency=afterany:$j1 --export=ALL,RUN=ag_scooby_base train.sbatch
# Extra args after the script name are passed to the reference trainer (e.g. --max-steps N).
source ./common.sh
RUN="${RUN:-ag_scooby_ft160k_mixed_repro}"
OUT="$ACESO_RUNS/$RUN"
TRAINER="${TRAINER:-$REF}"          # point at a modified trainer for SSA variants; keep REF for the baseline
python -I -u -W ignore "$TRAINER" --auto-resume --backbone alphagenome --decoder scooby \
    --out "$OUT" --embedding "$EMB" --workers 8 "$@"
