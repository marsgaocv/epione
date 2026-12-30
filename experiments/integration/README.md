# Mouse ATAC prediction with a frozen ACESO decoder

Serves: Mouse prediction for [#1 and #2](../../GOAL.md)

## Setup

[Question #2](../../GOAL.md) concerns the contribution of **routing** when the readout already receives cell state. [P1–P9 protocol](../../research/ssa_aceso/pilot/README.md) uses GSE205117, stage-A step 14,500, cached 524,288 bp inputs and 6,144 output bins of 32 bp. The adapter operates on the central 196,608 bp after the trunk. Seed 0, 256 training windows, 64 validation windows, 64 sampled cell slots per window and 1,000 updates. “Per-cell” Pearson can mix different nuclei across windows. The developmental assay in P10–P11C uses a larger panel. All entries are retrospective.

## Questions

### Did changing cell assignments improve prediction?

**So far.** The route sets changed substantially, yet the DNA-only query and even a local MLP remained competitive. The direction of the developmental swap effect reversed under combined contrast training and bin modulation. These are one-seed ablations on reused validation data. Permutations measure sensitivity conditional on one trained model.

Runs: `p1-*`, `p2-*`, `ssa-*`, `gamma-*`


### What does the baseline establish?

**So far.** The published decoder loaded and scored above random initialization. Fresh training resumed correctly in a separate pipeline check. Fold 3 was used in E1 and [residual work](../residual/README.md). Fold 4 informed checkpoint and method choices. The early pilots establish neither a new independent test nor trunk acceleration.

Runs: `aceso-*`

## Pilots

### T0 · Restore the environment and check inputs

The [baseline report](../../research/ssa_aceso/docs/BASELINE_VALIDATION_REPORT.md) and [job ledger](../../research/ssa_aceso/docs/EXPERIMENTS.md) record the failed wheel installation and recovery with archived conda and pip pins (55751229), 30 tests passed and one skipped. The [missing BED and unsuccessful reconstruction](../../research/ssa_aceso/docs/fold_status.md) led to an independent split for pipeline tests. The [authors’ Borzoi smoke script](../../research/ssa_aceso/docs/aceso_smoke_assessment.md) was assessed only.

### T1 · Verify the checkpoint

55767012 lacked Ninja. In 55767536, all 156 trainable tensors loaded and received finite gradients. The [integration survey](../../research/ssa_aceso/docs/ssa_integration_survey.md) estimated a small attention share of total FLOPs. Profile 55767537 and initial E2 submission 55768650 were cancelled before starting.

### E1 · Evaluate published weights

55768638 failed offline revision lookup. 55770299 scored stage A and Axis at log Pearson 0.1561 and 0.1551 over 32 original fold-3 windows. A shell array error interrupted the control, completed in 55771262 at 0.0064.

### E2 · Exercise training and recovery

55769162 hit the same cache failure. 55770300 trained 80 steps on the independent split but attempted to change the saved budget. E2b (55774962) had warmup longer than training. E2c (55805076, 55805077, 55805082) resumed from step 40 to 60 with all 14 comparisons exact.

[E3 and E4](../../research/ssa_aceso/docs/PROPOSAL_E3_E4.md) remained proposals. T2 and T3 exact reproduction were blocked in the early record. The later [preflight](../../research/ssa_aceso/docs/FROZEN_SSA_PREFLIGHT.md) validated the supplied original BED for the pilots. No matching T2 or T3 result is recorded here.

### P1 · Add a gated adapter

[56568719](../../research/ssa_aceso/pilot/RESULTS.md) matched frozen predictions at initialization. Fixed-cell training raised log Pearson from 0.158760 to 0.158920. Cross-cell top-four Jaccard reached 0.9976.

### P2 · Resample cells each epoch

[56574081](../../research/ssa_aceso/pilot/PILOT2.md) still reached 0.9928 Jaccard. [Diagnostic 56579935](../../research/ssa_aceso/pilot/DIAGNOSTIC_P2.md) found a 35.2-fold DNA-to-cell query norm ratio at step 1,000. Shuffling adapter states changed log Pearson by −0.0000012.

### P3 · Balance query norms

[56583157](../../research/ssa_aceso/pilot/PILOT3.md) used fixed scale 4.00277 after separate normalization. Jaccard fell to 0.6869 while log Pearson fell slightly and shuffle effects varied by checkpoint.

### P4 · Remove cell input to retrieval

[B-SSA, 56586935](../../research/ssa_aceso/pilot/PILOT4.md), retained the cell-specific readout. Log Pearson reached 0.159065 versus 0.158981 for P3. Specificity slightly favored P3.

### P5 · Add multiplicative conditioning

[56589307](../../research/ssa_aceso/pilot/PILOT5.md) produced FiLM interaction score SD only 0.030% of additive cell SD. The gamma gradient RMS in [56594222](../../research/ssa_aceso/pilot/run-56594222-gamma.log) was about 1.19 × 10⁻¹² at step 1,000.

### P6 · Reduce AdamW epsilon for gamma

A CPU/GPU mismatch in the measurement code stopped 56632817 before update 1. [56634250](../../research/ssa_aceso/pilot/PILOT6.md) restarted fresh. Gamma RMS rose roughly 1,196-fold with mixed metric changes. In [audit 56635420](../../research/ssa_aceso/pilot/AUDIT_P6.md), shuffling changed 52.46% of top-four sets but only 0.04338% relative RMS of total logits.

### P7 · Reduce epsilon elsewhere

[56637761](../../research/ssa_aceso/pilot/PILOT7.md) used 10⁻¹² for all adapter tensors except the gate. Log Pearson rose from P6’s 0.158978 to 0.159374 while specificity fell from 0.060988 to 0.060842.

### P8 · Repeat the DNA-only control

[56661118](../../research/ssa_aceso/pilot/PILOT8.md) trailed P7 by 0.000044 log Pearson at step 1,000 after slightly leading at steps 100–500. Removing cell input disabled both the cell query and FiLM.

### P9 · Compare local and dense alternatives

[56675546](../../research/ssa_aceso/pilot/PILOT9.md) found log Pearson 0.159489 for P9-A (parameter-matched local MLP), 0.159311 for P9-B (dense) and 0.159330 for P8. Cached inference took 0.5254, 0.8155 and 5.4713 ms/window respectively. P8 redundantly computed the same update per cell. Both controls shared it.

### P10 · Measure developmental effects

[56756065](../../research/ssa_aceso/pilot/PILOT10.md) measured E8.75 versus E8.0 log₂ fold change for 1,228 peak–type pairs in eight types, 610 fold-4 windows and 3,086 cells. Only 49 pairs fell in the earlier 64 windows. Normalizing on the 610 windows differed from the archive. A mixed archive preview exposed fold-3 summary information.

Pooled Pearson was 0.51152 for stage A, 0.51165 for P7, 0.51077 for P8, 0.51111 for P9-A, 0.51189 for P9-B and 0.56655 for Axis, selected on this metric. Cross-stage versus same-stage swaps of top-four indices within type reduced P7 Pearson by 0.000425 on average across 20 pairings but increased sign accuracy.

### P11A · Train with stage contrast

[P11-A](../../research/ssa_aceso/pilot/PILOT11A.md) trained in 57066175, then hit a readout indexing error. 57068069 failed a batch-size-sensitive top-four check. 57070296 used full-panel queries and checked direct attention without retraining. Stage-paired sampling and a split KL term together gave developmental r = 0.51126.

### P11B · Vary the correction within each block

[P11-B](../../research/ssa_aceso/pilot/PILOT11B.md) replayed P7 in 57072340. Four per-bin factors in 57072462 broke the constant 2,048 bp correction with ATAC loss alone. Developmental r reached 0.51220 and the cross-minus-same swap effect shrank to −0.000009.

### P11C · Combine stage contrast and bin modulation

[P11-C, 57078300](../../research/ssa_aceso/pilot/PILOT11C.md), reached r = 0.51311 with slope 0.04881 versus 0.10387 for Axis. Cross-stage swaps increased r relative to same-stage swaps in all 20 pairings (mean +0.000683), while direction accuracy fell. Correct assignment of the retrieved indices has no consistent advantage here.
