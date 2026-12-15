#!/bin/bash
#SBATCH --job-name=aceso-gpu-debug
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=../../../../logs/%x.%j.out
# T1: GPU/env sanity, JIT CUDA build path (for SSA), AlphaGenome trunk + published decoder forward/backward.
NEED_NVCC=1
source ./common.sh
rc=0                                   # run both checks even if the first fails; fail the job if either does
python "$SSA_DIR/smoke/env_check.py" || rc=1
python "$SSA_DIR/smoke/trunk_forward.py" || rc=1
echo "T1 overall: $([[ $rc == 0 ]] && echo PASS || echo FAIL)"
exit $rc
