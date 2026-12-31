#!/bin/bash
#SBATCH --job-name=rb-obs-train
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R0-A: observed insertions of the GSE205117 training-sample cells in the 143 benchmark windows (type_mean source).
# The author's reference/t1_observed.py, unmodified. Writes obs_gse205117_train{,_halfA}.npz + cells_gse205117_train.tsv
# into $EPIONE_ROOT/paper/fig3/results/t1 (the overlay; $SCRATCH/epione is only read).
source ./common.sh
python -I "$RB_DIR/reference/t1_observed.py" --cohort gse205117_train
