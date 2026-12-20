#!/bin/bash
#SBATCH --job-name=ssa-frozen
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=../pilot/%x-%j.log
set -eu
export PILOT_START=$(date +%s)
unset SITE
source ./common.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
python -u "$SSA_DIR/pilot/run.py" "$SSA_DIR/pilot/run-$SLURM_JOB_ID"
