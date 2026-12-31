#!/bin/bash
#SBATCH --job-name=rb-scooby-tierb
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R2 tier-b predictions: Scooby + residual (scVI thinned-panel states), and both residual Borzoi models with the
# baseline looked up by panel-only labels instead of the full-transcriptome cohort labels.
source ./common.sh
S="$RB_OUT/scvi_refit"
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r2_scooby_resid/best.pt" --name r2_scooby_resid --residual --z "$S/z_thinned_scvi.npy"
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r1_borzoi/best.pt" --name r1_borzoi_panellab --residual --labels "$S/labels_panel.tsv"
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r2_scooby_resid/best.pt" --name r2_scooby_resid_panellab --residual \
    --z "$S/z_thinned_scvi.npy" --labels "$S/labels_panel.tsv"
