#!/bin/bash
#SBATCH -J stats46
#SBATCH -t 00:15:00
#SBATCH --mem=6G
#SBATCH -o cpu-%j.log
set -eu
source ../../env/paths.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c selections.sha256
"$ACESO_ENV/bin/python" -u stats.py
