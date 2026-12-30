#!/bin/bash
#SBATCH --job-name=ssa-p27
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --output=../pilot/run-%A-%a-p27.log
set -eu
export PILOT_START=$(date +%s)
source ../env/paths.sh
export EPIONE_ROOT="$ACESO_SITE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$L_SCRATCH_JOB/p27-triton" TMPDIR="$L_SCRATCH_JOB"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO/research/ssa_aceso/pilot:$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
arms=(A B C)
"$ACESO_ENV/bin/python" -u "$ACESO_REPO/epione/P27/train.py" "$ACESO_REPO/research/ssa_aceso/pilot/run-$SLURM_JOB_ID" "${arms[$SLURM_ARRAY_TASK_ID]}"
