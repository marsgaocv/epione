# Mouse single-cell ATAC and developmental prediction with a trained adapter

Serves: [question #2](../../GOAL.md). This series asks whether selecting DNA blocks separately for each cell adds predictive value beyond a cell-conditioned readout.

## Setup

Starting from mouse ACESO step 14,500, each 1,000-step phase replayed the same 8,000 draws from 256 training windows, including 3,990 paired stage draws. The objective combined ATAC loss and scaled developmental KL. The fixed fold-4 panels measured ATAC log Pearson on 64 windows with 64 cells each and developmental log2 fold-change Pearson on 1,228 peak–type observations in 610 windows. Higher correlations are better. The same windows and seed were reused throughout. Axis-Contrast was selected on this developmental endpoint.

## Questions

### Does cell-specific selection improve prediction?

**So far.** Cell embeddings changed attention weights and predictions even with shared selection. P12 nearly matched P11-C on the developmental panel. P13-A captured most of the improvement seen with joint training. Under equal additional steps, P15 readout training gave higher developmental correlation than P14 adapter training, though P14 gave slightly higher direction accuracy and ATAC specificity. These are single-seed development comparisons.

Runs: `ssa-*`

## Pilots

### P12 · Share the Top-4 selection across cells

[57082975](../../research/ssa_aceso/pilot/PILOT12.md) replaced P11-C's cell-dependent selector with DNA-only scores while keeping FiLM in gist and token attention. Developmental r was 0.51299 versus 0.51311 for P11-C. Shuffling only the adapter's cell embeddings changed prediction RMS by 0.457% versus 2.402%, with little change in ATAC correlation. This isolates selection from soft conditioning.

### P13 · Train the readout alone or jointly with SSA

[57086898](../../research/ssa_aceso/pilot/PILOT13.md) compared **P13-A** (readout only) and **P13-B** (joint). Developmental r rose from 0.51152 frozen to 0.53735 and 0.53755 respectively. P13-B's gate reached only 0.000063 and index swaps barely moved predictions.

### P14 · Freeze the trained readout before fitting SSA

[57098311](../../research/ssa_aceso/pilot/PILOT14.md) added a fresh adapter to P13-A. Developmental r reached 0.53791. Across 20 paired permutations, cross-stage versus same-stage index swaps changed r by −0.0000009 on average. The [log](../../research/ssa_aceso/pilot/run-57098311-p14.log) records a resource-table type error after evaluation and fingerprint verification. The saved report and P15 comparison retain the results.

### P15 · Spend the second phase on readout training

[57100934](../../research/ssa_aceso/pilot/PILOT15.md) restarted AdamW, warmup and dropout from P13-A weights, replaying the draws used in P14. Developmental r reached 0.54366, direction accuracy 77.52% versus P14's 77.69%, and specificity 0.05964 versus 0.06019. Training took 113 versus 262 cumulative seconds excluding feature extraction and evaluation. The control matches steps, with a fresh optimizer and different compute cost.
