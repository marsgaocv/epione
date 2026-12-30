# Mouse ATAC and developmental prediction at 524 kb and 1 Mb

Serves: [#1 and #5](../../GOAL.md)

## Setup

Axis-Contrast step 4,000, fold 4. Expand the flanks of a fixed 196,608 bp target from 163,840 to 425,984 bp per side. The same 64 ATAC windows and 610 developmental windows (1,228 peak–type records, E8.75 versus E8.0) recur across pilots. Pointwise 95% intervals use 2,000 paired window resamples. They omit variation across training seeds. Cell slots can change identity across windows.

## Questions

### Does a longer input help at fixed attention density?

**So far.** Frozen 12.5% SSA gained 0.000258 in ATAC log correlation [0.000010, 0.000514]. Fused dense gained 0.000411 [0.000172, 0.000664]. Neither showed clear improvement in specificity or developmental correlation. The SSA developmental slope fell by 0.00463 [−0.00534, −0.00399] from an already compressed scale.

Runs: `ssa-p26-*`, `report26-*`

### Does adaptation change the result?

**So far.** The dense ATAC advantage shrank after readout training to 0.000093 [−0.000073, 0.000256]. With LoRA it was 0.000154 [0.000025, 0.000292]. Neither pilot included short SSA, so the sparse length effect after training remains unidentified.

Runs: `ssa-p27-*`, `p27-*`, `ssa-p28-*`, `p28-*`

## Pilots

### P26 · Frozen context extension

[57255573](../../research/ssa_aceso/pilot/PILOT26.md) ran all nine layers at both lengths. Keeping eight raw blocks changes density from 12.5% to 6.25%. At 1 Mb this gave a 9.192× core speedup over fused dense but just 1.033× overall (1,021 vs 1,055 ms, one L40S, 64 forwards). Both peaked at 18.123 GiB. The sparse pass still took 1.762× its short counterpart. Its long-minus-short prediction change correlated 0.846 with the dense change, with 56.25% relative L2 error. This contrasts with 0.99936 correlation of the full long outputs.

Reports 57255689 and 57266950 failed a correlation check. 57267164 completed. Use the paired float64 estimates above separately from the float32 endpoint table.

### P26B · P26-B subgroup analysis

[Report](../../epione/P26B/report.html) and [table](../../epione/P26B/results.csv) reuse P26. Comparisons conditional on observed signal or differential peaks are descriptive. Multiplicity adjustment covered 1,000 ATAC and 215 developmental subgroup tests. Zero and low-positive blocks showed lower log-scale MSE after extension across all five contrasts after adjustment. No direct test compared gain sizes across groups.

### P27 · Adapt the readout

[524 kb fused A, 1 Mb fused B and 1 Mb SSA 6.25% C](../../epione/P27/README.md) received 1,000 updates each (57271654, 57271655, 57271653, report 57273575). [ATAC loss fell](../../epione/P27/overall.csv) in all arms while developmental slopes fell and MSE rose. A deteriorated more, narrowing a gap. No post-tuning pairwise subgroup difference survived correction.

### P28 · Add Transformer LoRA

[Paired analysis](../../epione/P28/README.md) used the same training draws. Compared with P27, all three arms lost a little ATAC correlation and recovered some developmental slope and MSE. Developmental correlation differences included zero. [C minus B log correlation](../../epione/P28/overall.csv) was −0.000115 [−0.000307, 0.000083]. See [P29–P30](../ssa_aceso/README.md#p29) for the backward implementation confound.

[Main allocations](../../epione/P28/resources.csv) are listed separately. Smoke 57276816 preceded failed cache checks 57278272–74. Preserving tensor strides restored baseline agreement in smoke 57279244. Full jobs 57279459, 57280054 and 57280097 wrote developmental outputs before a tensor shadowed a path. All three failed. Report 57280106 checked saved endpoints and reconstructed fold changes. The final post-development fingerprint is missing.
