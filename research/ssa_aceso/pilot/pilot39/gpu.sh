#!/bin/bash
#SBATCH -J aceso-p39
#SBATCH -p gpu
#SBATCH -C GPU_SKU:L40S
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 00:40:00
#SBATCH -o gpu-%j.log
set -euo pipefail
source ../../env/paths.sh
export EPIONE_ROOT="$ACESO_SITE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$L_SCRATCH_JOB" TRITON_CACHE_DIR="$L_SCRATCH_JOB/triton"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO/research/ssa_aceso/pilot:$ACESO_REPO:$ACESO_EXTERNAL/scooby-dbfe6cd"
export ACESO_AG_WEIGHTS="$HF_HOME/hub/models--gtca--alphagenome_pytorch/snapshots/$AG_REVISION/model_all_folds.safetensors"
(cd ../pilot32 && sha256sum -c frozen.sha256)
sha256sum -c frozen.sha256
"$ACESO_ENV/bin/python" -u candidates.py
