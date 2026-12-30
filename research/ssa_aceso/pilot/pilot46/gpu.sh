#!/bin/bash
#SBATCH -J aceso-p46
#SBATCH -p gpu
#SBATCH -C GPU_SKU:L40S
#SBATCH -G 1
#SBATCH -c 2
#SBATCH --mem=40G
#SBATCH -t 00:45:00
#SBATCH -o gpu-%j.log
set -euo pipefail
source ../../env/paths.sh
export EPIONE_ROOT="$ACESO_SITE" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$L_SCRATCH_JOB" TRITON_CACHE_DIR="$L_SCRATCH_JOB/triton"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ACESO_REPO/research/ssa_aceso/pilot:$ACESO_REPO:$ACESO_EXTERNAL/scooby-dbfe6cd"
export ACESO_AG_WEIGHTS="$HF_HOME/hub/models--gtca--alphagenome_pytorch/snapshots/$AG_REVISION/model_all_folds.safetensors"
sha256sum prepare.py predict.py mouse.py reference.py
"$ACESO_ENV/bin/python" -u prepare.py
"$ACESO_ENV/bin/python" -u predict.py
sha256sum regions.tsv r1.npz frozen.npz > selections.sha256
