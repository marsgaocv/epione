#!/bin/bash
#SBATCH --job-name=p30-profile
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --output=../pilot/run-%j-p30.log
set -eu
export PILOT_START=$(date +%s)
source ../env/paths.sh
export EPIONE_ROOT="$ACESO_SITE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$L_SCRATCH_JOB/p30-triton" TMPDIR="$L_SCRATCH_JOB"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO/research/ssa_aceso/pilot:$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
export PYTHONPATH="$ACESO_REPO/epione/P28:$PYTHONPATH"
out="$ACESO_REPO/research/ssa_aceso/pilot/run-$SLURM_JOB_ID"
cd "$ACESO_REPO/epione/P30"
"$ACESO_ENV/bin/python" -u measure.py "$out" profile
