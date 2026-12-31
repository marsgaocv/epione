#!/bin/bash
#SBATCH --job-name=rb-predict-tierb
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R1-eval A: tier-b (GSE280587, 143 windows, thinned panel z) predictions for three decoders (resumable per window):
#   aceso_full = published ACESO-sparse (axesw step 4000; the paper's Fig 3 row) -- also checks our harness against
#                the 3 archived windows;  acesoA = stage-A best (R1's initialisation);  r1_quick = R1, residual form.
source ./common.sh
W="$ACESO_WEIGHTS/aceso_sparse"
python -I "$RB_DIR/predict_tierb.py" --ckpt "$W/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt" --name aceso_full
python -I "$RB_DIR/predict_tierb.py" --ckpt "$W/decoder_ag_scooby_ft160k_mixed.best.pt" --name acesoA
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r1_quick/best.pt" --name r1_quick --residual
python -I - <<'PY'
import os, numpy as np
T1 = os.environ["EPIONE_ROOT"] + "/paper/fig3/results/t1"
for w in ("t057", "t068", "t084"):                      # our predictions vs the archived ones of the same checkpoint
    a = np.load(f"{T1}/pred_ag32_scooby_axesw_s4000_gpu/{w}.npz"); b = np.load(f"{T1}/pred_aceso_full/{w}.npz")
    ra, rb = a["R_gse280587_thinned"].ravel(), b["R_gse280587_thinned"].ravel(); ok = np.isfinite(ra) & np.isfinite(rb)
    print(f"harness check {w}: r = {np.corrcoef(np.log1p(ra[ok]), np.log1p(rb[ok]))[0, 1]:.5f}, "
          f"median rel. diff = {np.median(np.abs(rb[ok] - ra[ok]) / (np.abs(ra[ok]) + 1e-12)):.4f}")
PY
