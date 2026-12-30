# Mouse ATAC transfer to GSE280587 with reference priors

Serves: Companion controls for [#1 and #2](../../GOAL.md)

## Setup

The tier-b panel comprises 143 windows, 4,476 peaks and 9,000 cells. Reference profiles come from GSE205117. PB1 scores pseudobulk profiles across peaks, PB2 scores deviations from the across-type mean, PB3 scores differential log fold changes. SC1 is single-cell AUROC and SC3 measures within-type correlation. Higher is better. The evaluation used available cells instead of the missing archived subsample list. SC3 lacked a split-half ceiling.

The original branch remains separate. Read its design, results and metric definitions without switching branches using

```bash
git show 30048f4:research/residual_baseline/README.md
git show 30048f4:research/residual_baseline/RESULTS.md
git show 30048f4:research/residual_baseline/reference/t2_metrics.py
```

Saved tables and job logs reside under `$ACESO_RUNS/residual_baseline/` and `$ACESO_LOGS/rb-*`. The report summarizes several successive runs. The branch tip identifies the report, not the exact source of every job.

## Questions

### Does better pseudobulk accuracy imply better cell-specific predictions?

**So far.** Reference type means already surpassed published ACESO on pooled PB1 and PB2. Training a correction improved those metrics further, with little single-cell benefit. Changing the prior altered the apparent contribution of sequence. These controls did not use SSA.

Runs: `rb-*`

## Pilots

### R0 · Add predicted within-type deviations after training

55980454 and 55980458 used only three windows (151 regions, 3,328 evaluable cells). Log-space addition barely moved the type mean. Additive share corrections reached PB2 0.421 versus 0.415 for the mean. The small panel left the difference uncertain.

### R1 · Learn a correction to the type mean

After the four-step smoke test 55982690, 55984924 trained 500 steps with a leave-one-out type profile multiplied by the decoder output scaled to start at unity. On the 32 [E1 windows](../integration/README.md#e1), log Pearson reached 0.1645 versus 0.1568 at step zero. The long run 56024260 plateaued through step 1,000 and was cancelled after logging step 1,200, superseding the report’s “in progress” status.

56024230 and 56024243 evaluated the full tier-b panel. PB2 was 0.482 [0.474, 0.489] for R1 versus 0.464 [0.457, 0.471] for the type mean and 0.394 [0.388, 0.400] for Axis (95% peak bootstrap intervals). The paired median SC1 gain over the type mean was 0.0003. SC3 was 0.012 versus 0.015 for Axis. Borzoi gave PB2 0.483 under the same recipe (56039064, 56039066, 56039070). Similar point estimates do not establish equivalence.

### R2 · Compare embeddings, labels and lookup baselines

56067857 refit scVI. 56067859 failed an assertion about readout dimensions. 56076786 completed training. Evaluations 56076801, 56077064, 56077066, 56077077 and 56080110 covered full and panel-only labels, type and stage means, and 30-neighbor lookup.

Using the type prior, scVI and ACESO states gave PB2 0.480 and 0.483. Within-type stage correlations were 0.227 and 0.194 versus 0.318 for published ACESO. Panel-only labels raised them to 0.362 and 0.350 while SC1 fell to 0.843. Lookup alone reached 0.351 and segment A–V r = 0.268 on a noisy ten-pseudobulk subset. Label agreement with full-transcriptome calls was only 68%.

### R3 · Learn on a state-neighbor prior

56088157, 56088165 and 56088167 used 30 neighbors. PB3 rose from 0.668 with the type prior to 0.696, but PB2 fell to 0.461. Within-type stage r = 0.346 did not exceed lookup alone. This pilot ID is distinct from the report’s R3 stage metric.

### C1 · Mask the Borzoi input at inference

56090161 tasks 0–7, 56090168 and 56093736 compared the full 524 kb input, the 196,608 bp target alone and tiled masking. Plain Borzoi PB2 fell from 0.397 to 0.394 without flanks and to 0.373 with 2 kb margins on 16 kb tiles. Residual Borzoi gave 0.4827, 0.4827 and 0.4820. Plain PB3 moved in the opposite direction (0.571 to 0.593 at the shortest setting). The task and prior matter. Inference-time masking cannot settle the value of extending ACESO beyond its training context.
