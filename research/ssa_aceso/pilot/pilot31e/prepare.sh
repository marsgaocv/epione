#!/bin/bash
#SBATCH -J prepare31e
#SBATCH -p normal
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 00:10:00
#SBATCH -o prep-%j.log
set -euo pipefail
source ../../env/paths.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$ACESO_ENV/bin/python" -u prepare.py
sha256sum variants.tsv truth.tsv states.tsv inputs.npz > cohort.sha256
