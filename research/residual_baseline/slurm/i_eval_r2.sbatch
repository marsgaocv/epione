#!/bin/bash
#SBATCH --job-name=rb-eval-r2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R2 tier-b metrics (now with PB3): Scooby + residual vs ACESO + residual, cohort vs panel-only baseline labels; r1 = AlphaGenome R1.
source ./common.sh
python -I "$RB_DIR/resid_eval.py" --pred pred_aceso_full --no-comb --boot 200 \
    --extra r1=pred_r1_quick,bz=pred_bz_full,r1_borzoi=pred_r1_borzoi,r2_scooby_resid=pred_r2_scooby_resid,r1_borzoi_panellab=pred_r1_borzoi_panellab,r2_scooby_resid_panellab=pred_r2_scooby_resid_panellab \
    --out "$RB_OUT/tierb_143win_r2"
