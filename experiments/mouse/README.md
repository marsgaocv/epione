# Mouse ATAC prediction across replicates

Serves: [#2](../../GOAL.md)

## Setup

[Selection](../../research/ssa_aceso/pilot/pilot46/prepare.py) used replicate 1 (R1) coverage to choose 64 chromosome-stratified fold-4 windows among 1,260 eligible. Each target is the central 2,048 bp, aggregated by eight cell types at E8.0 and E8.75. These are 16 pseudobulk groups per region. R1 and R2 here denote biological replicates, independent of the [residual study](../residual/README.md) model names.

## Questions

### Do choices made on R1 transfer to R2 at the same loci?

**So far.** Group-specific selection reduced R2 centered MSE by 0.498% [0.308, 0.736] against shared selection. The gain in between-type contrast correlation was 0.00106 [0.00052, 0.00166]. The developmental correlation change was 0.00026 [−0.00075, 0.00091]. The observed signal is small and conditional on access to R1 labels at each locus.

Runs: `*p46-*`, `stats46-*`

## Pilots

### P46 · Freeze selections before scoring replicate 2

[Prediction](../../research/ssa_aceso/pilot/pilot46/predict.py) uses Axis-Contrast step 4,000, R1 embeddings and four local SSA candidates from [P41](../variant/README.md#p41). Minimize R1 squared error per region across groups (Shared) or separately (Cell). Choices differed in 567/1,024 slots. The first job 57431977 failed exact equality at a maximum absolute difference of 2.08 × 10⁻¹⁷. Resume 57432939 passed with a changed mouse.py hash. [57432951](../../research/ssa_aceso/pilot/pilot46/cpu-57432951.log) verified hashes and scored the saved choices.

[Results](../../research/ssa_aceso/pilot/pilot46/results.tsv) and [estimator](../../research/ssa_aceso/pilot/pilot46/stats.py). Centering subtracts the region mean over groups. Against fixed C0, Shared reduced R2 centered MSE by 0.317% and Cell by 0.814%. Cell correlated 0.99957 with fused predictions, yet its correlation with R2 was 0.929 absolute, 0.435 centered and 0.047 for stage changes. R1–R2 stage concordance was itself only 0.282.

The 2,000 region resamples quantify window uncertainty for this replicate pair. R2 concordance was printed during preparation. Choice code uses R1 only, but R2 was visible. No independent loci, individual-cell prediction benefit or label-free selector were demonstrated.
