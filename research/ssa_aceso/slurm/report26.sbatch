#!/bin/bash
#SBATCH --job-name=report26
#SBATCH --partition=normal
#SBATCH --constraint=CPU_GEN:SKX
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --output=../pilot/report26-%j.log
set -eu
source ../env/paths.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$L_SCRATCH_JOB" TMPDIR="$L_SCRATCH_JOB"
cd ../pilot
"$ACESO_ENV/bin/python" pilot26/report26.py "run-$1" > "run-$1/report.md"
cp "run-$1/"{accuracy,scaling}.png pilot26/
cp "run-$1/report.md" PILOT26.md
