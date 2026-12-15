#!/bin/bash
#SBATCH --job-name=aceso-smoke-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# T3: from-scratch training with the published defaults (accum 8, data seed 0) for 40 steps, then resume to 60.
# Recorded reference (runs/ag_scooby_ft160k_mixed/train.log): loss 0.1340 @ step 20, 0.1199 @ step 40 (warm-up
# phase, so the LR at these steps does not depend on --max-steps).
source ./common.sh
OUT="$ACESO_RUNS/smoke_train_${SLURM_JOB_ID}"
COMMON=(--out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" --data-seed 0 --workers 4
        --eval-every 20 --val-seqs 4 --save-every 20)
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.before.tsv"
python -I -u -W ignore "$REF" "${COMMON[@]}" --max-steps 40
python -I -u -W ignore "$REF" "${COMMON[@]}" --max-steps 60 --auto-resume
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.after.tsv"
diff "$OUT.before.tsv" "$OUT.after.tsv" && echo "PASS data tree unchanged"
python - "$OUT/train.log" <<'PY'
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
loss = {r["step"]: r["loss"] for r in rows if "loss" in r}
ref = {20: 0.13403, 40: 0.11988}
ok = all(math.isfinite(v) for v in loss.values()) and max(loss) >= 60
for s, r in ref.items():
    d = abs(loss.get(s, float("nan")) - r) / r
    print(f"step {s}: loss {loss.get(s)} vs recorded {r} (rel diff {d:.1%})"); ok &= d <= 0.10
spd = [r["s_per_step"] for r in rows if "s_per_step" in r]; mem = [r["gpu_gb"] for r in rows if "gpu_gb" in r]
print(f"s/step median {sorted(spd)[len(spd)//2]:.2f}, gpu {max(mem):.1f} GB; steps logged {sorted(loss)}")
print("PASS T3" if ok else "FAIL T3"); sys.exit(0 if ok else 1)
PY
