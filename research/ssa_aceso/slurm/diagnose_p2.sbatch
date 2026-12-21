#!/bin/bash
#SBATCH --job-name=ssa-p2-diag
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=../pilot/run-%j-diagnostic.log
set -eu
export PILOT_START=$(date +%s)
unset SITE
source ./common.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
python -u "$SSA_DIR/pilot/diagnose_p2.py" "$SSA_DIR/pilot/run-$SLURM_JOB_ID"
