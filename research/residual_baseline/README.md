# Residual baseline (R0): type_mean baseline + ACESO residual

Branch `research/residual-baseline`, from `research/ssa-aceso` @ `655ef2a`. The branch is exploratory. If the idea
does not hold up, delete it and return to `655ef2a`.

## Motivation
The paper's Fig 3 benchmark (tier b, GSE280587; `paper/fig3/results/t2/metrics_axesw_vs_scooby.tsv`) gives:
- ACESO-sparse vs `scooby_rna`: within about 0.003 on every metric.
- Both score below `type_mean` (observed reference ATAC pooled per cell type) on SC1, SC2, PB1, PB2 and PB3.

Following the residual framing of CellGemma (a strong baseline plus a learned residual), R0 asks a post-hoc
question: does ACESO carry within-type information that improves on `type_mean` when it only supplies the
deviation from the type average?

## Rows
| row | definition |
|---|---|
| `aceso` | ACESO-sparse (`ag32_scooby_axesw_s4000`), thinned-panel input |
| `type_mean` | as in `reference/t2_metrics.py`: GSE205117 training-sample insertions pooled per cell type |
| `comb_log` | log q = log q_type + (log a_c − log ā_type): additive residual in log space |
| `comb_add` | q = max(q_type + (a_c − ā_type), 0): additive residual in count (share) space |

Here a_c is ACESO's share of the window total for cell c. ā_type is the mean of a over the cohort's cells of that
type, computed from predictions only.

## Deviations from the paper's harness
These are forced by inputs missing from the archive. Rows within one run remain like-for-like.
- SC metrics use every evaluable cell, because the shared subsample list `percell_cells_*.txt` is missing.
- SC3 has no split-half ceiling, because the GSE280587 fragments are not available.
- PB3 is skipped while `pyedger` is not installed.

## Steps
1. `make_site.sh` builds the overlay `$SCRATCH/epione_work/site_resid` (EPIONE_ROOT).
2. `slurm/a_observed_train.sbatch` runs the author's `t1_observed.py --cohort gse205117_train`, unmodified (CPU).
3. `slurm/b_smoke_eval.sbatch` runs `resid_eval.py` on the 3 windows whose ACESO predictions are archived (all S1).
4. (Needs approval) GPU regeneration of ACESO predictions for all 143 windows, then the full evaluation.

The author's scripts are copied verbatim in `reference/` (checksums in `SOURCE.sha256`).

## Results
See `RESULTS.md` once runs finish.
