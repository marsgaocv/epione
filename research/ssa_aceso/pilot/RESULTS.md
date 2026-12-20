# Frozen mouse ACESO pilot · job 56568719

One seed, 256 train and 64 validation windows with 64 cells each. No test evaluation. The original stage-A step 14,500 decoder and the initialized adapter matched on all reported metrics. The frozen parameter digest remained unchanged. Both smoke updates passed and were discarded before training.

| Metric | Frozen | SSA step 1,000 | Change | Relative change |
|---|---:|---:|---:|---:|
| Log Pearson | 0.15875952 | 0.15892005 | +0.00016053 | +0.1011% |
| Per-cell Pearson | 0.15847985 | 0.15849882 | +0.00001897 | +0.0120% |
| Specificity r | 0.05898072 | 0.06083541 | +0.00185469 | +3.1446% |
| Validation loss | 0.00035081035 | 0.00035072106 | −8.9291e−8 | −0.0255% |
| Training loss | 0.00030854339 | 0.00030846981 | −7.3574e−8 | −0.0238% |

Changes above are SSA minus baseline. The JSONL gain fields reverse the sign for loss. PB1 and PB2 are absent from this validation pipeline. Per-cell Pearson follows the trainer's column-wise calculation across windows with potentially different cells.

| Step | Gate | Top-four Jaccard across cells | Log Pearson |
|---:|---:|---:|---:|
| 0 | 0 | 0.941220 | 0.158760 |
| 100 | 0.006282 | 0.939947 | 0.158778 |
| 250 | 0.023061 | 0.943963 | 0.158995 |
| 500 | 0.034141 | 0.985712 | 0.158938 |
| 1,000 | 0.035323 | 0.997613 | 0.158920 |

Log Pearson peaked at step 250. The final loss improvement was small. Cells chose nearly identical sets of chunks at the end. Differences in weights within those sets remain possible. This pilot cannot isolate the effect of cell conditioning or establish superiority over dense attention.

One L40S, 612 seconds allocated (0.170 GPU-hours including startup, extraction, smoke and evaluation). Shared extraction peaked at 9.905 GiB allocated. Cached baseline scoring took 5.17 s (0.097 GiB, zero trainable parameters). The adapter had 427,521 trainable parameters, averaged 0.1901 s per eight-window optimizer step and peaked at 1.298 GiB after backbone release. The two-update smoke test with the backbone resident peaked at 2.876 GiB.

Local artifacts are in `run-56568719/` and `ssa-frozen-56568719.log`. All five adapter checkpoints were reloaded and checked. The compact metrics log is preserved alongside this report.
