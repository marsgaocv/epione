#!/bin/bash
#SBATCH --job-name=aceso-e2-pipeline
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=../../../../logs/%x.%j.out
# E2: real-data pipeline validation with FRESH weights on the INDEPENDENT split (folds/aceso_mm10_folds_seed0.bed, seed 0:
# train/val/test disjoint whole blocks, test = original fold 3). Published defaults (accum 8, lr 2e-4, warm-up 1000, 64 nuclei per
# window, data seed 0). Phase A: 80 optimizer steps from scratch; phase B: --auto-resume to 120.
# Checks: finite loss, decreasing trend, validation runs, checkpoints written, resume continues at step 80.
# Loss values are compared only QUALITATIVELY with the recorded curve (different training windows).
SITE="$SCRATCH/epione_work/site_indep_seed0"
source ./common.sh
OUT="$ACESO_RUNS/e2_pipeline_${SLURM_JOB_ID}"
ARGS=(--out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" --data-seed 0 --workers 6
      --eval-every 40 --val-seqs 8 --save-every 40)
mkdir -p "$OUT"; bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.inputs.before.tsv"
python -I -u -W ignore "$REF" "${ARGS[@]}" --max-steps 80
ls "$OUT" > "$OUT.files_after_phaseA.txt"
mv "$OUT/DONE" "$OUT/DONE.phaseA"     # the trainer writes DONE at the end; --auto-resume would exit on it
python -I -u -W ignore "$REF" "${ARGS[@]}" --max-steps 120 --auto-resume
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.inputs.after.tsv"
rc=0; diff "$OUT.inputs.before.tsv" "$OUT.inputs.after.tsv" && echo "PASS input data unchanged" || rc=1
python - "$OUT" <<'PY' || rc=1
import json, math, os, sys
out = sys.argv[1]
rows = [json.loads(l) for l in open(f"{out}/train.log") if l.startswith("{")]
loss = [(r["step"], r["loss"]) for r in rows if "loss" in r]
val = [(r["step"], r["val_pearson_log"]) for r in rows if "val_pearson_log" in r]
print("loss:", loss); print("val_pearson_log:", val)
files = sorted(os.listdir(out)); print("files:", files)
steps = [s for s, _ in loss]
ok_finite = all(math.isfinite(v) for _, v in loss)
ok_trend = len(loss) >= 4 and sum(v for _, v in loss[-2:]) < sum(v for _, v in loss[:2])
ok_resume = max(steps) >= 120 and steps.count(80) <= 2 and min(s for s in steps if s > 80) <= 100
ok_ckpt = all(f in files for f in ("last.pt", "best.pt", "step40.pt", "step80.pt", "step120.pt"))
spd = [r["s_per_step"] for r in rows if "s_per_step" in r]; mem = [r["gpu_gb"] for r in rows if "gpu_gb" in r]
for k, v in dict(finite=ok_finite, decreasing=ok_trend, resume=ok_resume, checkpoints=ok_ckpt).items():
    print(f"{'PASS' if v else 'FAIL'} {k}")
print(f"s/step median {sorted(spd)[len(spd)//2]:.2f}  gpu {max(mem):.1f} GB")
sys.exit(0 if (ok_finite and ok_trend and ok_resume and ok_ckpt) else 1)
PY
exit $rc
