#!/bin/bash
#SBATCH --job-name=rb-eval-ctx
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# C1: tier-b metrics for the context-ablation rows next to the full-context Borzoi rows.
source ./common.sh
X=r1_borzoi=pred_r1_borzoi
for t in flank0 m32k m8k m2k; do X="$X,r1bz_$t=pred_c1_r1bz_$t,bz_$t=pred_c1_bz_$t"; done
python -I "$RB_DIR/resid_eval.py" --pred pred_bz_full --no-comb --boot 200 --extra "$X" --out "$RB_OUT/tierb_143win_ctx"
