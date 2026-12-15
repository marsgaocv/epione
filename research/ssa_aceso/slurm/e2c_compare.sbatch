#!/bin/bash
#SBATCH --job-name=aceso-e2c-compare
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=../../../../logs/%x.%j.out
# CPU comparison of the E2c reference and interrupted runs (submit with --dependency=afterok:<ref>:<int>).
source ./common.sh
TAG="${TAG:-e2c}"
python "$SSA_DIR/smoke/compare_resume.py" "$ACESO_RUNS/${TAG}_reference" "$ACESO_RUNS/${TAG}_interrupted"
