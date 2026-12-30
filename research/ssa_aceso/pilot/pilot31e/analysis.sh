#!/bin/bash
#SBATCH -p normal
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J stats31e
#SBATCH -o stats-%j.log
set -euo pipefail
source ../../env/paths.sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$L_SCRATCH_JOB/mpl"
sha256sum -c frozen.sha256
for stage in B C D; do "$ACESO_ENV/bin/python" -u "$stage.py"; done
