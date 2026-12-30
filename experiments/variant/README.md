# Human variant scoring cost and GTEx direction

Serves: [#2 and #5](../../GOAL.md)

## Setup

Reuse [P31-B and P31-E](../human/README.md#p31b). The two sets are disjoint by variant and allele key. They reuse the same tissue reference and prior analyses. Each GTEx left-ventricle slope is compared with the predicted signed ATAC effect averaged over matched fetal or adult heart states. The two groups share the same bulk target. Intervals are pointwise 95% from 2,000 paired variant-cluster resamples, keeping associated genes together.

## Questions

### How much does sparse attention add after optimizing dense scoring?

**So far.** In P41 one sparse candidate was slightly faster than optimized dense. Evaluating four candidates together consumed that saving. The large gain against Original includes changes to the decoder and embedding computation.

Runs: `*p41-*`

### Does choosing separate routes for fetal and adult groups help?

**So far.** A shared choice using true directions could attain each group's best direction count on both cohorts. Fixed candidate C3 had no established adult advantage on the larger cohort. Bulk direction cannot identify a state-specific mechanism.

Runs: `p42-*`, `*p43-*`

## Pilots

### P41 · Share computation across local alternatives

[Timing per REF/ALT pair](../../research/ssa_aceso/pilot/pilot41/timing.tsv) on 128 variants was 1,597 ms Original A, 780 ms fused with local decoding B, 765 ms sparse C0 alone (mode C), and 782 ms for C0–C3 together (mode D). Peak allocation stayed at 18.14 GiB. [Selected outputs](../../research/ssa_aceso/pilot/pilot41/cpu-57374973.log) reproduced P39's choices and effects exactly. [Fidelity](../../research/ssa_aceso/pilot/pilot41/downstream.tsv) to Original improved under hindsight selection.

57371810 and 57372008 failed intermediate checks. [Preliminary](../../research/ssa_aceso/pilot/pilot41/preliminary/) 57373648/57373651 was superseded by 57374966/57374973 with [strict layout checks](../../research/ssa_aceso/pilot/pilot41/benchmark.py), tiled alternatives and original MLP shapes.

### P42 · Explore direction rescue

[57383813](../../research/ssa_aceso/pilot/pilot42/results.tsv) reused P41. Adult C3 got 97/134 signs right versus Original's 93/134. All four candidates missed 33/134. The apparent gain motivated validation.

### P43 · Check the C3 contrast on 836 other variants

[Protocol](../../research/ssa_aceso/pilot/pilot43/protocol.md) and [comparison](../../research/ssa_aceso/pilot/pilot43/comparison.tsv). 57384126 ran B and D and verified D0 against saved C0. 57384173 reproduced P42 and analyzed 861 associations. Adult C3 minus fused was 0.00 percentage points [−2.19, 1.99] in direction and −0.00238 [−0.02399, 0.01733] in Spearman. Both contrasts against Original also included zero.

Group choices differed on 59/836 variants, yet none required conflicting choices to maximize correct signs. The shared oracle gained 6.27 points [4.26, 8.30] over fused in adults using the answers themselves. P43's C timing comes from the older P31-E path, so use P41 for matched implementation costs.
