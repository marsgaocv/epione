#!/bin/bash
#SBATCH --job-name=ssa-p8
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=../pilot/run-%j-p8.log
set -eu
export PILOT_START=$(date +%s) PILOT7=1 PILOT8=1
unset SITE
source ./common.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$SSA_DIR/pilot:$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
python -u -c 'import run; run.main()' "$SSA_DIR/pilot/run-$SLURM_JOB_ID"
