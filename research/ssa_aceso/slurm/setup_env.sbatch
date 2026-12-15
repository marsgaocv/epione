#!/bin/bash
#SBATCH --job-name=aceso-setup-env
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# Build/sync the uv environment from env/requirements.lock.txt. Submit from research/ssa_aceso/slurm.
set -euo pipefail
bash ../env/build_env.sh "$@"
