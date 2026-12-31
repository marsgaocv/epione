#!/bin/bash
#SBATCH --job-name=rb-eval-r3
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R3: every tier-b metric (incl. PB3), R3 within-type stage DAR and heart-segment DAR for the kNN-prior residual model
# next to the main rows.
source ./common.sh
python -I "$RB_DIR/resid_eval.py" --pred pred_aceso_full --no-comb --boot 200 \
    --extra bl_knn30=pred_bl_knn30,r1_borzoi=pred_r1_borzoi,r2_scooby_resid=pred_r2_scooby_resid,r1_borzoi_panellab=pred_r1_borzoi_panellab,r3_knn_borzoi=pred_r3_knn_borzoi \
    --out "$RB_OUT/tierb_143win_r3"
M=r3_knn_borzoi
python -I "$RB_DIR/reference/t3_segment_dar.py" --cohort gse280587 --tag "" --models "$M" --out-suffix _rb_r3
python -I "$RB_DIR/extra/t5_within_stage_t2.py" --tag "" --models "$M" --out-suffix _rb_r3
