# Human ATAC variant effects and heart eQTLs

Serves: [questions #2 and #5](../../GOAL.md). Historical results below come from saved tables.

## Setup

Human ACESO Stage B step 7,937 used 524,288 bp of hg38, forward REF and ALT, BF16 and 64 cells per state. The [score](../../research/ssa_aceso/pilot/pilot31e/score.py) is the log₂ ALT/REF ratio of predicted accessibility near the variant (±1,024 bp, pseudocount 0.0001). DNA-only SSA keeps 8 of 64 chunks per head and query chunk in nine layers.

**Biological comparison.** Compare heart-state averages with GTEx v10 left-ventricle eQTL slopes (PIP ≥ 0.9). The same variant score can serve multiple genes. Bulk slopes provide no direct fetal or cell-state truth. The 95% intervals use 2,000 paired variant resamples. Genes and windows can overlap between cohorts.

**Approximation.** Compare SSA effects with Original dense outputs across 51 states. Ranking and routing use 24 fetal and 23 adult biological states, excluding controls. P32–P39 reuse the P31-B variants and optimize agreement with Original.

## Questions

### Does SSA preserve regulatory effects?

**So far.** P31-E supports agreement with Original for large effects and variant screening. State winners were less stable. GTEx rank correlations moved in opposite directions between pilot and validation, with intervals compatible with no change. No equivalence margin was specified.

Runs: `*31*e-*`, `*p31b-*`, `p31c-*`, `p31d-*`, `p31f-*`


### Can a state-specific route improve predictions?

**So far.** Selecting routes with access to Original reduced approximation error. Neighbor transfer still required dense predictions in other states for the same variant. The state contrasts in P35–P36 show why beating a swapped assignment alone is insufficient.

Runs: `aceso-p32-*`, `oracle32-*`, `p33-*`, `p34-*`, `p35-*`, `p36-*`, `*p39-*`

## Pilots

### P31B · P31-B pilot cohort

[57329397 and 57329473](../../research/ssa_aceso/pilot/pilot31b/summary.tsv) sampled 128 of 964 eligible variants (134 associations). SSA versus Original effect Pearson was 0.9956. Matched GTEx Spearman changed by −0.0169 fetal and −0.0076 adult, with both intervals crossing zero.

### P31C · P31-C small effects and rankings

[57330755](../../research/ssa_aceso/pilot/pilot31c/cpu-57330755.log) failed exact equality. [57330854](../../research/ssa_aceso/pilot/pilot31c/cpu-57330854.log) checked rounding within tolerance (maximum discrepancy 1.19 × 10⁻⁷). Fetal [sign agreement](../../research/ssa_aceso/pilot/pilot31c/results.tsv) rose from 72.5% in the weakest quartile to 100% in the strongest.

### P31D · P31-D near ties

[57331416](../../research/ssa_aceso/pilot/pilot31d/summary.tsv) stratified by the gap between the two largest absolute Original effects. Fetal winner agreement rose from 28.1% to 100% across extreme quartiles (32 variants each).

### P31E · P31-E locked validation

The [protocol](../../research/ssa_aceso/pilot/pilot31e/protocol.md) reserved the other 836 SNVs (861 associations). [Preparation](../../research/ssa_aceso/pilot/pilot31e/prep-57333993.log) confirmed zero overlap by ID and allele key. Scoring 57334225, analysis 57334226 and reporting 57334426 produced the [cohort comparison](../../research/ssa_aceso/pilot/pilot31e/report.html).

- [Latency and accuracy](../../research/ssa_aceso/pilot/pilot31e/B.tsv) on one L40S were measured Original first. Time per allele pair fell from 1.600 to 1.231 s (1.299×), peak allocation stayed at 18.14 GiB. Fused dense was absent.
- Effect Pearson against Original was 0.9971. [Winner agreement](../../research/ssa_aceso/pilot/pilot31e/results.tsv) was 63.8% fetal and 61.8% adult, versus 76.7% and 73.2% for archived predictions. The [gap dependence](../../research/ssa_aceso/pilot/pilot31e/D.tsv) persisted.
- Matched GTEx Spearman rose from 0.298 to 0.316 fetal (difference interval −0.0004 to 0.0374) and 0.319 to 0.333 adult (−0.0031 to 0.0301). Adult sign accuracy gained 2.32 percentage points [0.35, 4.32], but mismatched states also gained 1.97 points. These comparisons used DNA-only routing.

### P31F · P31-F screen variants by peak effect

[57346958](../../research/ssa_aceso/pilot/pilot31f/screen.tsv) compared variant lists in both cohorts. In the 836, SSA recovered 98.8% fetal and 95.2% adult of Original's top 84. This measures retrieval of model predictions.

### P32 · Estimate the best possible choice among four routes

[57347131 and 57347132](../../research/ssa_aceso/pilot/pilot32/oracle.tsv) compared intact SSA with three [rank swaps](../../research/ssa_aceso/pilot/pilot32/protocol.md) at fixed sparsity. Pooled effect MSE in units of 10⁻⁵ was 14.14 for intact SSA, 8.80 for one hindsight choice per variant and 6.52 for one per state (cell minus shared −2.28 [−3.22, −1.51]). Both oracles used the target predictions.

### P33 · Hold out one state

[57349334](../../research/ssa_aceso/pilot/pilot33/metrics.tsv) chose candidates using three nearest embedding neighbors. MSE fell versus all other donors, random donors and shuffled embeddings in both age groups. The variants remained shared.

### P34 · Restrict donors to the same age group

[57351096](../../research/ssa_aceso/pilot/pilot34/report.html) repeated P33 with within-group controls and split total error into mean and centered components. The gain over all eligible donors came mostly from the mean. Both centered MSE difference intervals crossed zero.

### P35 · Hold out both states of a contrast

[57352126](../../research/ssa_aceso/pilot/pilot35/metrics.tsv) tested 276 fetal and 253 adult pairs per variant. Matching routes beat swapping them. Against a shared route, matched contrast MSE differences in units of 10⁻⁵ were −0.25 [−1.33, 0.77] fetal and −0.07 [−0.92, 0.73] adult.

### P36 · Remove donor mean error

[57352710](../../research/ssa_aceso/pilot/pilot36/report.html) held P35 choices fixed. Subtracting candidate-specific donor bias improved swapped assignments and worsened matched ones. Corrected matched contrast error exceeded shared in the fetal group.

### P39 · Localize the oracle effect

[57355958 and 57356013](../../research/ssa_aceso/pilot/pilot39/oracle.tsv) compared all-layer swaps (A), final-layer swaps (B) and [splicing](../../research/ssa_aceso/pilot/pilot39/candidates.py) only final-layer outputs near the variant (C). B and C retained 67.5% and 67.2% of A's pooled shared-minus-cell MSE gap, with intervals spanning roughly 41–103%. C computed both outputs. This is a localization ablation with no demonstrated deployment speedup.
