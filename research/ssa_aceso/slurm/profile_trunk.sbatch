#!/bin/bash
#SBATCH --job-name=aceso-profile
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=../../../../logs/%x.%j.out
# Read-only bottleneck profile of the unmodified decoder (synthetic input). See smoke/profile_trunk.py.
source ./common.sh
python "$SSA_DIR/smoke/profile_trunk.py" --cells 64 --repeats 3 --out "$ACESO_LOGS/profile_trunk.${SLURM_JOB_ID}.json"
