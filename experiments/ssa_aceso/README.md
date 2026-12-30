# Attention approximation and computational efficiency

Serves: [questions #1 and #5](../../GOAL.md). These pilots replace attention inside the DNA backbone. The [cell-conditioned adapter](../mouse_training/README.md) is a separate intervention.

## Setup

Mouse ACESO on one L40S, BF16, 524,288 bp, nine layers. P16–P23 use step 14,500. P24–P25 use Axis-Contrast step 4,000. Density counts retained raw tokens and excludes pooled summaries (gists). Relative L2 measures error against a dense reference. Lower is better. ATAC log Pearson and developmental log2 fold-change Pearson compare with observations. Higher is better.

The standard uncached forward covers DNA through predictions for one window and 64 cells. Total attention includes the core, bias and pair updates. The fold-4 panels reuse 64 ATAC windows and 610 developmental windows. P25 changes the split. P29–P30 measure cached forward and backward batches at up to 1 Mb.

## Questions

### Does selecting chunks by content improve the approximation?

**So far.** SSA had lower final prediction error than local attention with or without gists across four densities in P23. The advantage over Local + Gist at 12.5% recurred on held-out genomic targets in P25. Biological metrics varied by endpoint. The experiments establish neither general superiority nor equivalence to dense prediction.

Runs: `ssa-p17-*`, `ssa-p18-*`, `ssa-p19-*`, `ssa-p2*`, `p2*-report-*`, `p21-*`


### How much time does sparsity save beyond fusion?

**So far.** Fusion explained most of the forward gain over the original implementation. P25 shows a small additional saving from sparsity. The larger 1 Mb training advantage in P29 shrank when P30 fused both backward paths. Peak allocated memory was unchanged within those comparisons.

Runs: `ssa-p16-*`, `ssa-p17-*`, `ssa-p18-*`, `ssa-p23-*`, `ssa-p24-*`, `ssa-p25-*`, `p29-*`, `p30-*`

## Pilots

### P16 · Locate the bottleneck

[57106954](../../research/ssa_aceso/pilot/PILOT16.md) measured 763.31 ms per forward. The original dense core occupied 23.86% of time, limiting the ideal core-only speedup to 1.313×. The allocation peak occurred earlier in the convolutional encoder.

### P17 · Compare kernels on fixed activations

[57115443](../../research/ssa_aceso/pilot/PILOT17.md) tested tiled dense and per-head sparse attention with compact bias. Fused dense passed 576 real and 15 synthetic numerical checks. On real activations the original, fused and 12.5% SSA cores took 20.31, 1.09 and 0.232 ms per layer. SSA mean relative L2 was 0.104 against the original projection input. Each layer received the original activations. Longer synthetic lengths tested scaling only.

### P18 · Replace all nine layers

[57149436](../../research/ssa_aceso/pilot/run-57149436-p18.log) stopped on a timing-hook index error. [57150432](../../research/ssa_aceso/pilot/PILOT18.md) measured 762.38 ms original, 589.01 ms fused and 582.09 ms at 12.5% SSA. Halving density again gave 582.04 ms, with greater prediction error. All methods peaked at 9.865 GiB allocated.

### P19 · Remove gists, routing or attention

[57157731](../../research/ssa_aceso/pilot/PILOT19.md) measured final prediction error of 3.88% for SSA, 8.31% for NoGist, 12.47% for Local, 41.71% for Random and 245.36% with attention disabled. NoGist replayed saved SSA indices, so its reported timing excludes route production. NoGist and Local both slightly exceeded SSA on developmental correlation.

### P20 · Mask attention by genomic distance

[57167622](../../research/ssa_aceso/pilot/PILOT20.md) tested radii from 16 to 256 kb. In the top 1% of bins ranked by response to a 128 kb mask, SSA exceeded Local by 0.00194 in ATAC log r (paired 95% interval 0.00025 to 0.00378). Indirect paths remained and high signal could favor selection. The [log](../../research/ssa_aceso/pilot/run-57167622-p20.log) ends with a Pearson mismatch after model verification. The saved [report code](../../research/ssa_aceso/pilot/pilot20/report20.py) checks float32 and float64 separately. Report job 57175426 completed both checks.

### P21 · Match sensitive bins by signal

[CPU job 57175791](../../research/ssa_aceso/pilot/PILOT21.md) reused P20 outputs. No top-1% bins and only 8.9% of top-5% bins found controls within the same window and signal tolerance. In matched groups, SSA's advantage over Local and NoGist grew with sensitivity for fidelity. High-minus-low ATAC accuracy contrasts included zero.

### P22 · Give local attention the same gist budget

[57177611](../../research/ssa_aceso/pilot/PILOT22.md) combined eight nearby chunks with 56 complementary gists. Error fell to 6.76% versus Local's 12.47%, still above SSA's 3.88%. Local used per-token windows while Local + Gist used block-aligned windows, so that contrast also changes alignment.

### P23 · Compare density and measured costs

[57181216](../../research/ssa_aceso/pilot/PILOT23.md) combined measurements with 57150432 and 57177611. At a 5.542% error ceiling, the smallest tested budgets were 256 raw tokens for SSA, 1,024 for Local + Gist and 2,048 for Local. Total attention took 13.77, 15.61 and 17.87 ms respectively. Cross-job variation limits absolute forward comparisons. Local at 50% led developmental correlation while SSA at 12.5% led ATAC log r.

### P24 · Switch to the official Axis-Contrast decoder

[57203800](../../research/ssa_aceso/pilot/PILOT24.md) found 3.68% prediction error for 12.5% SSA versus 5.93% for Local + Gist on fold 4. SSA minus fused developmental r was −0.000043 (paired 95% interval −0.001930 to 0.001804). The decoder had been selected on this validation endpoint.

### P25 · Evaluate the fixed comparison on fold 3

[57239315](../../research/ssa_aceso/pilot/PILOT25.md) followed the [fixed protocol](../../research/ssa_aceso/pilot/pilot25/protocol.md) on 64 sampled ATAC windows and 1,229 peak–type records in 608 developmental windows. Targets were held out for SSA development. E1 had scored published decoders on this fold. Cells were reused and flanks could overlap.

At 12.5%, SSA reduced prediction error versus Local + Gist by 1.734 percentage points (95% interval 1.275 to 2.381). Relative to fused dense, SSA changed ATAC log r by −0.000059 [−0.000288, 0.000134] and developmental r by −0.000813 [−0.002907, 0.001279]. Loss increased by 7.455e−8 [1.528e−8, 1.388e−7]. These pointwise 95% intervals use 2,000 paired window draws and float64 moments.

Original, fused, Local + Gist and SSA took 760.406, 585.549, 578.402 and 578.867 ms respectively. SSA cut core time from 9.883 to 2.051 ms versus fused, yielding 1.0115× for the full forward. Each peaked at 9.865 GiB allocated.

### P29 · Audit the 1 Mb training cost

[57313991](../../epione/P29/audit.md) stopped on a small per-tensor gradient norm discrepancy. [57315268](../../epione/P29/README.md) retained the diagnostic and added gradient-vector checks. At 1 Mb, 6.25% SSA took 12.655 s per eight-window batch versus 22.000 s dense. Backward accounted for 9.029 of the 9.345 s saved. Both implementations rebuilt individual head graphs. [Paired accuracy estimates](../../epione/P29/paired.csv) reuse P28 predictions. The 1 Mb sparse developmental slope was lower by 0.000429 [0.000125, 0.000711] despite an inconclusive correlation difference.

### P30 · Fuse both backward paths

[57320025](../../epione/P30/README.md) compared original and fused backward implementations with the same tiled forwards. With fusion, 1 Mb dense took 13.374 ± 0.084 s and 6.25% SSA took 11.688 ± 0.068 s (mean ± SD, six timed batches each), a 1.144× speedup at 14.055 GiB peak. Gradient checks condition on fixed discrete routes. Both P29 and P30 used cached CNN features and stopped at clipping, excluding cache construction, optimizer updates and validation.
