#!/bin/bash
#SBATCH --job-name=rb-knn-tierb
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S|GPU_SKU:H100_SXM5
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# R3 tier-b predictions: residual on the kNN30 prior (ACESO state, training-sample pool), Borzoi trunk.
source ./common.sh
python -I "$RB_DIR/predict_tierb.py" --ckpt "$RB_OUT/r3_knn_borzoi/best.pt" --name r3_knn_borzoi --residual \
    --prior knn --prior-k 30 --prior-embedding "$ACESO_SITE/gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet"
