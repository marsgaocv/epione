#!/bin/bash
#SBATCH --job-name=rb-eval-all
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# Tier-b metrics for every row: AlphaGenome (aceso paper row, acesoA, r1) and Borzoi (bz_full, r1_borzoi), type_mean.
source ./common.sh
python -I "$RB_DIR/resid_eval.py" --pred pred_aceso_full --no-comb --boot 200 \
    --extra acesoA=pred_acesoA,r1=pred_r1_quick,bz=pred_bz_full,r1_borzoi=pred_r1_borzoi --out "$RB_OUT/tierb_143win_ag_vs_bz"
