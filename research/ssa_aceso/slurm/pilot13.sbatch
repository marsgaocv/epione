#!/bin/bash
#SBATCH --job-name=ssa-p13
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=../pilot/run-%j-p13.log
set -eu
export PILOT_START=$(date +%s)
source ../env/paths.sh
export EPIONE_ROOT="$ACESO_SITE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO/research/ssa_aceso/pilot:$ACESO_REPO:$EPIONE_ROOT/external/scooby-dbfe6cd"
"$ACESO_ENV/bin/python" -u ../pilot/pilot13/train.py "$ACESO_REPO/research/ssa_aceso/pilot/run-$SLURM_JOB_ID"
cd ../pilot
export MPLCONFIGDIR="$L_SCRATCH_JOB/p13-mpl" PYTHONIOENCODING=utf8
"$ACESO_ENV/bin/python" pilot13/report.py "run-$SLURM_JOB_ID" > PILOT13.md
