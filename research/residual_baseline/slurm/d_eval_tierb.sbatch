#!/bin/bash
#SBATCH --job-name=rb-eval-tierb
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R1-eval B: depth-normalised Fig 3 metrics on all 143 tier-b windows: aceso (paper row) / acesoA / r1 / type_mean /
# post-hoc comb_log, comb_add.
source ./common.sh
python -I "$RB_DIR/resid_eval.py" --pred pred_aceso_full --extra acesoA=pred_acesoA,r1=pred_r1_quick --boot 200 \
    --out "$RB_OUT/tierb_143win"
