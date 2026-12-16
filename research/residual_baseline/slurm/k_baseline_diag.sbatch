#!/bin/bash
#SBATCH --job-name=rb-baseline-diag
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# Reference-only baselines (no model): type, type x nearest stage, kNN30 on the ACESO state (extra/baseline_preds.py),
# scored with every tier-b metric (resid_eval.py incl. PB3), heart-segment DAR and R3 within-type stage DAR.
source ./common.sh
python -I "$RB_DIR/extra/baseline_preds.py" --k 30 --embedding "$ACESO_SITE/gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet"
M=bl_type,bl_typestage,bl_knn30,aceso_full,r1_borzoi
python -I "$RB_DIR/reference/t3_segment_dar.py" --cohort gse280587 --tag "" --models "$M" --out-suffix _rb_bl
python -I "$RB_DIR/extra/t5_within_stage_t2.py" --tag "" --models "$M" --out-suffix _rb_bl
python -I "$RB_DIR/resid_eval.py" --pred pred_aceso_full --no-comb --boot 200 \
    --extra bl_type=pred_bl_type,bl_typestage=pred_bl_typestage,bl_knn30=pred_bl_knn30,bz=pred_bz_full,r1_borzoi=pred_r1_borzoi \
    --out "$RB_OUT/tierb_143win_baselines"
