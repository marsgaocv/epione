#!/bin/bash
#SBATCH --job-name=p27-report
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --cpus-per-task=1
#SBATCH --output=run-%j-p27-report.log
set -eu
source ../env/paths.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$L_SCRATCH_JOB/mpl" PYTHONIOENCODING=utf8
"$ACESO_ENV/bin/python" -Bu ../../../epione/P27/report.py "$@"
