#!/bin/bash
#SBATCH -p normal
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:10:00
#SBATCH -o cpu-%j.log
set -euo pipefail
source ../../env/paths.sh
sha256sum -c frozen.sha256
sha256sum -c analysis.sha256
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$L_SCRATCH_JOB/mpl"
"$ACESO_ENV/bin/python" -u report.py
