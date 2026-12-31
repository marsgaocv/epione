#!/bin/bash
#SBATCH --job-name=rb-smoke-eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=../../../../logs/%x.%j.out
# R0-B smoke: aceso / type_mean / comb_log / comb_add on the windows that already have ACESO predictions (3, all S1).
source ./common.sh
python -I "$RB_DIR/resid_eval.py" --windows available --boot 200 --out "$RB_OUT/smoke_3win"
