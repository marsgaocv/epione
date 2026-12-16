# Sourced by the sbatch scripts here. Explicit interpreter, provenance, aggregate-only logs.
set -euo pipefail
RB_DIR="$(cd "${SLURM_SUBMIT_DIR:-$(pwd)}/.." && pwd)"     # submit from research/residual_baseline/slurm
source "$RB_DIR/../ssa_aceso/env/paths.sh"
module purge
export PATH="$ACESO_ENV/bin:$PATH" CONDA_PREFIX="$ACESO_ENV"
export EPIONE_ROOT="${SITE:-$ACESO_WORK/site_resid}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
RB_OUT="$ACESO_RUNS/residual_baseline"; mkdir -p "$RB_OUT" "$ACESO_LOGS"
echo "=== provenance $(date -Iseconds) host $(hostname) job ${SLURM_JOB_ID:-none} cpus ${SLURM_CPUS_PER_TASK:-?}"
echo "repo $(cd "$ACESO_REPO" && git rev-parse --short HEAD) branch $(cd "$ACESO_REPO" && git rev-parse --abbrev-ref HEAD) dirty-hash $(cd "$ACESO_REPO" && git diff HEAD | sha1sum | cut -c1-12)"
(cd "$RB_DIR/reference" && sha256sum -c --quiet SOURCE.sha256) && echo "reference scripts: checksum ok"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "site $EPIONE_ROOT  folds $(readlink -f $EPIONE_ROOT/scooby_bench/mm10_folds.bed 2>/dev/null)"; echo "==="
