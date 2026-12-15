#!/bin/bash
#SBATCH --job-name=aceso-e2c-resume
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=../../../../logs/%x.%j.out
# E2c: minimal resume verification (supersedes E2b). The trainer's resume path (reference/resume_schedule.py) requires
# warm-up < budget, so the test uses --max-steps 60 --warmup 20: LR peaks at step 20 and decays linearly to 0 at
# step 60, so a resume at step 40 lands mid-decay. Two modes with IDENTICAL arguments (data seed 0, independent split):
#   MODE=reference    uninterrupted 60 steps
#   MODE=interrupted  killed by `timeout` after the step-40 checkpoint, then --auto-resume to 60
# smoke/compare_resume.py (slurm/e2c_compare.sbatch) compares LR, loss, optimizer/scheduler state and weights.
SITE="$SCRATCH/epione_work/site_indep_seed0"
source ./common.sh
: "${MODE:?MODE=reference|interrupted}"; TAG="${TAG:-e2c}"
OUT="$ACESO_RUNS/${TAG}_${MODE}"
ARGS=(--out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" --data-seed 0 --workers 6
      --max-steps 60 --warmup 20 --eval-every 20 --val-seqs 2 --save-every 20)
mkdir -p "$OUT"
if [[ "$MODE" == reference ]]; then
    python -I -u -W ignore "$REF" "${ARGS[@]}"
else
    set +e
    timeout --signal=TERM "${KILL_AFTER:-19m}" python -I -u -W ignore "$REF" "${ARGS[@]}"
    echo "phase A exit $? (124 = killed by timeout as intended)"
    set -e
    s=$(python -c "import torch;print(torch.load('$OUT/last.pt',map_location='cpu',weights_only=False)['step'])")
    echo "after kill: last.pt step $s"
    [[ "$s" == 40 ]] || { echo "FAIL kill landed at step $s, not 40: adjust KILL_AFTER"; exit 1; }
    python -I -u -W ignore "$REF" "${ARGS[@]}" --auto-resume
fi
