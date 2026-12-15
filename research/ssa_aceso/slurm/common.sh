# Sourced by every sbatch script in this directory. Makes the interpreter explicit and logs provenance.
# Logs carry versions, git state and aggregate metrics only (no barcodes / per-cell records).
set -euo pipefail
SSA_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"            # submit from research/ssa_aceso/slurm (see README)
SSA_DIR="$(cd "$SSA_DIR/.." && pwd)"
source "$SSA_DIR/env/paths.sh"

module purge
if [[ "${NEED_NVCC:-0}" == 1 ]]; then           # only for JIT-built CUDA kernels (SSA); torch wheels bundle CUDA
    # nvcc 12.4 needs a host gcc <= 13 (system gcc on CentOS 7 is 4.8.5); torch JIT builds need ninja
    module load devel
    module load ninja/1.13.1 gcc/12.4.0 cuda/12.4.0
    export CC=gcc CXX=g++ CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;9.0}"
fi
export PATH="$ACESO_ENV/bin:$PATH" CONDA_PREFIX="$ACESO_ENV"   # conda prefix: no activate script needed

export EPIONE_ROOT="${SITE:-$ACESO_SITE}"          # per-experiment overlay (differs only in the fold BED)
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"     # weights are pre-fetched; jobs never download
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$ACESO_RUNS" "$ACESO_LOGS"

echo "=== provenance $(date -Iseconds)"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  partition ${SLURM_JOB_PARTITION:-none}  cpus ${SLURM_CPUS_PER_TASK:-?}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python - <<'EOF'
import sys, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
EOF
echo "repo $( (cd "$ACESO_REPO" && git rev-parse HEAD)) branch $( (cd "$ACESO_REPO" && git rev-parse --abbrev-ref HEAD))" \
     "dirty-hash $(cd "$ACESO_REPO" && git diff HEAD | sha1sum | cut -c1-12)"
(cd "$SSA_DIR/reference" && sha256sum -c --quiet <(sed "s#  .*/#  #" SOURCE.sha256)) && echo "reference scripts: checksum ok"
FOLDS_BED="$EPIONE_ROOT/scooby_bench/mm10_folds.bed"
echo "site $EPIONE_ROOT  folds $(readlink -f "$FOLDS_BED" 2>/dev/null || echo MISSING)  sha256 $(sha256sum "$FOLDS_BED" 2>/dev/null | cut -c1-16)"
echo "==="

REF="$SSA_DIR/reference/train_aceso_decoder.py"
W="$ACESO_WEIGHTS/aceso_sparse"
EMB="$ACESO_SITE/gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet"
