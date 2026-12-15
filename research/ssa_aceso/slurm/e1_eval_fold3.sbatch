#!/bin/bash
#SBATCH --job-name=aceso-e1-eval-fold3
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# E1: leakage-free held-out scoring of published ACESO-sparse decoders on the ORIGINAL fold 3 (verified complete:
# gse205117/merfish_eval/fold3_windows.tsv; every published decoder was trained without folds 3 and 4).
# Unmodified reference trainer, eval-only BED (fold-3 windows labelled as its validation fold), lr = 0 => weights
# unchanged; validation metric code identical to the one that logged val r 0.1662 on fold 4.
# Not a reproduction of a recorded number (none exists for this protocol on fold 3): expected to be of the same
# magnitude as the recorded fold-4 value if the pipeline is correct; scratch init gives the floor.
#   VAL_SEQS (default 32): fold-3 windows scored, sampled with random_state=0.
#   RUNS (default all): space-separated subset of "stageA_best published_step4000 scratch_init".
SITE="$SCRATCH/epione_work/site_eval_fold3"
source ./common.sh
VAL_SEQS="${VAL_SEQS:-32}"
OUT="$ACESO_RUNS/e1_eval_fold3_${SLURM_JOB_ID}"; mkdir -p "$OUT"
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT/inputs.before.tsv"
NOOP=(--backbone alphagenome --decoder scooby --embedding "$EMB" --lr 0 --cellstate-lr 0 --warmup 1
      --max-steps 1 --accum 1 --eval-every 1 --val-seqs "$VAL_SEQS" --data-seed 0 --workers 6)
declare -A CK=([stageA_best]="$W/decoder_ag_scooby_ft160k_mixed.best.pt"
               [published_step4000]="$W/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt"
               [scratch_init]="")
rc=0
RUNS="${RUNS:-stageA_best published_step4000 scratch_init}"
for name in $RUNS; do
    echo "--- $name"
    init=(); [[ -n "${CK[$name]}" ]] && init=(--init-from "${CK[$name]}")
    # ${init[@]+...}: an empty array is "unbound" under set -u in bash 4.2
    python -I -u -W ignore "$REF" --out "$OUT/$name" "${NOOP[@]}" ${init[@]+"${init[@]}"} || { echo "FAIL run $name"; rc=1; }
done
bash "$SSA_DIR/smoke/data_snapshot.sh" "$OUT/inputs.after.tsv"
diff "$OUT/inputs.before.tsv" "$OUT/inputs.after.tsv" && echo "PASS input data unchanged" || rc=1
python - "$OUT" "$VAL_SEQS" $RUNS <<'PY'
import json, os, sys
out, n = sys.argv[1], int(sys.argv[2]); res = {}
for name in sys.argv[3:]:
    p = f"{out}/{name}/train.log"
    rows = [json.loads(l) for l in open(p) if "val_pearson_log" in l] if os.path.exists(p) else []
    res[name] = rows[-1] if rows else None
    r = rows[-1] if rows else {}
    print(f"{name:20s} val_pearson_log {r.get('val_pearson_log', float('nan')):.4f}  "
          f"per_cell {r.get('val_pearson_per_cell', float('nan')):.4f}  spec_r {r.get('val_spec_r', float('nan')):.4f}")
json.dump({"protocol": f"original fold 3, {n} windows (random_state=0), 64 random nuclei/window, lr=0 no-op",
           "recorded_reference": {"stageA_best_on_fold4_32win": 0.16615}, "results": res},
          open(f"{out}/e1_results.json", "w"), indent=1)
PY
exit $rc
