#!/bin/bash
#SBATCH --job-name=aceso-smoke-eval
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# T2: reproduce the recorded validation metric of the published stage-A decoder with the unmodified reference
# script. lr = 0 => one no-op optimizer step, then validation on the same 32 fold-4 windows (random_state=0).
# Expected: val_pearson_log ~= 0.1662 (runs/ag_scooby_ft160k_mixed/train.log, step 14500).
source ./common.sh
OUT="$ACESO_RUNS/smoke_eval_${SLURM_JOB_ID}"
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.before.tsv"
python -I -u -W ignore "$REF" --out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" \
    --init-from "$W/decoder_ag_scooby_ft160k_mixed.best.pt" --lr 0 --cellstate-lr 0 --warmup 1 \
    --max-steps 1 --accum 1 --eval-every 1 --val-seqs 32 --data-seed 0 --workers 4
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.after.tsv"
diff "$OUT.before.tsv" "$OUT.after.tsv" && echo "PASS data tree unchanged"
python - "$OUT/train.log" <<'PY'
import json, sys
v = [json.loads(l) for l in open(sys.argv[1]) if "val_pearson_log" in l][-1]["val_pearson_log"]
ok = abs(v - 0.16615) <= 0.01
print(f"{'PASS' if ok else 'FAIL'} T2 val_pearson_log {v:.4f} vs recorded 0.1662 (tol 0.01)"); sys.exit(0 if ok else 1)
PY
