#!/bin/bash
#SBATCH --job-name=ssa-p9
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=../pilot/run-%j-p9.log
set -eu
export PILOT_START=$(date +%s)
unset SITE
source ./common.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$SSA_DIR/pilot:$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
python -u "$SSA_DIR/pilot/pilot9.py" "$SSA_DIR/pilot/run-$SLURM_JOB_ID"
