#!/bin/bash
#SBATCH --job-name=rb-within-metrics
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=../../../../logs/%x.%j.out
# The paper's within-type metrics on tier-b predictions (pyedger 0.2.1, vendored in $EPIONE_ROOT/lib_vendor):
#  - heart-segment DAR, A-V and OFT-V (reference/t3_segment_dar.py, verbatim; --cohort gse280587 = the tier-b cells
#    with a segment label, the paper's results/t3_subsample) -> $EPIONE_ROOT/paper/fig3/results/t3_subsample<suffix>
#  - R3 within-type stage DAR, E8.5-E7.75 and E9-E8.5 (extra/t5_within_stage_t2.py = t5 restricted to T2)
#    -> $EPIONE_ROOT/paper/fig3/results/t5/within_stage<suffix>.tsv
# MODELS = comma list of pred_<name> directories (no tag); SUFFIX names the output.
source ./common.sh
MODELS="${MODELS:-aceso_full,bz_full,r1_quick,r1_borzoi}"; SUFFIX="${SUFFIX:-_rb}"
python -I "$RB_DIR/reference/t3_segment_dar.py" --cohort gse280587 --tag "" --models "$MODELS" --out-suffix "$SUFFIX"
python -I "$RB_DIR/extra/t5_within_stage_t2.py" --tag "" --models "$MODELS" --out-suffix "$SUFFIX"
