#!/bin/bash
#SBATCH --job-name=aceso-fetch-assets
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# Download AlphaGenome weights, mm10, fold BED, scooby@dbfe6cd; then build the site overlay and run T0 data check.
HF_HUB_OFFLINE=0
source ./common.sh
bash "$SSA_DIR/assets/fetch_assets.sh"
bash "$SSA_DIR/site/make_site.sh"
python "$SSA_DIR/smoke/data_check.py"
