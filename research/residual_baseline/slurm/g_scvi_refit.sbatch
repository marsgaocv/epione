#!/bin/bash
#SBATCH --job-name=rb-scvi-refit
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R2: refit of the paper's RNA-only scVI (scooby_rna input; weights not archived), the tier-b thinned-panel latent,
# and panel-only cell-type labels (scooby_rna/scvi_refit.py). scvi-tools 1.4.2 lives in a separate venv layered on
# the ACESO env ($ACESO_WORK/envs/scvi); the ACESO env itself is unchanged.
source ./common.sh
export NCPU=8 PYTHONNOUSERSITE=1 NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba" MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl"
"$ACESO_WORK/envs/scvi/bin/python" -I "$RB_DIR/scooby_rna/scvi_refit.py" --out "$RB_OUT/scvi_refit" \
    --matched "$ACESO_WORK/scooby_rna_src/project/paper/fig3/results/t2/matched/input"
