#!/bin/bash
#SBATCH --job-name=aceso-e2b-resume
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# E2b: interruption + resume test (E2 phase A already verified training/validation/checkpointing to step 80).
# The trainer refuses to resume with a changed budget (resume_schedule.py), so both phases use the SAME
# --max-steps 60. Phase A is killed by `timeout` mid-run (like a time limit / preemption); phase B resumes from the
# last atomic last.pt. LR is in warm-up (1,000 steps) for all steps, and data order is deterministic, so the resumed
# step-60 loss is compared with E2's uninterrupted step-60 loss (0.09191; dropout/bf16 make it non-bitwise).
SITE="$SCRATCH/epione_work/site_indep_seed0"
source ./common.sh
OUT="$ACESO_RUNS/e2b_resume_${SLURM_JOB_ID}"
ARGS=(--out "$OUT" --backbone alphagenome --decoder scooby --embedding "$EMB" --data-seed 0 --workers 6
      --max-steps 60 --eval-every 20 --val-seqs 4 --save-every 20)
mkdir -p "$OUT"; bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.inputs.before.tsv"
set +e
timeout --signal=TERM "${KILL_AFTER:-17m}" python -I -u -W ignore "$REF" "${ARGS[@]}"
echo "phase A exit $? (124 = killed by timeout as intended)"
set -e
echo "after kill: $(python -c "import torch;c=torch.load('$OUT/last.pt',map_location='cpu',weights_only=False);print('last.pt step',c['step'])")"
python -I -u -W ignore "$REF" "${ARGS[@]}" --auto-resume
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT.inputs.after.tsv"
rc=0; diff "$OUT.inputs.before.tsv" "$OUT.inputs.after.tsv" && echo "PASS input data unchanged" || rc=1
python - "$OUT" <<'PY' || rc=1
import json, math, os, sys
out = sys.argv[1]
rows = [json.loads(l) for l in open(f"{out}/train.log") if l.startswith("{")]
loss = [(r["step"], r["loss"]) for r in rows if "loss" in r]
print("loss (both phases):", loss)
l60 = [v for s, v in loss if s == 60]
ok_done = os.path.exists(f"{out}/DONE") and any(s == 60 for s, _ in loss)
ok_finite = all(math.isfinite(v) for _, v in loss)
rel = abs(l60[-1] - 0.09191) / 0.09191 if l60 else float("nan")
ok_match = rel <= 0.10
print(f"{'PASS' if ok_done else 'FAIL'} resumed run reached step 60 and finished")
print(f"{'PASS' if ok_finite else 'FAIL'} finite loss")
print(f"{'PASS' if ok_match else 'FAIL'} resumed step-60 loss {l60[-1] if l60 else None} vs uninterrupted E2 0.09191 (rel diff {rel:.1%}, tol 10%)")
sys.exit(0 if (ok_done and ok_finite and ok_match) else 1)
PY
exit $rc
