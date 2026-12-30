# Pilot 12 | run-57082975

P11-C with DNA-only Top-4 selection. The normalized DNA query scores gist keys. P11-C averages scores across heads, so all cells and heads use one set per block. Gist softmax and unfolded token attention use the full FiLM query. Modulation remains at 32 bp and retrieval at 2,048 bp.

All initial tensors and 8,000 training draws matched job 57078300, including 3,990 paired draws over 127 contrasts. The frozen ACESO fingerprint, 256 training windows and 64 validation windows and cells were checked. Seed 0, ATAC plus P11-A scaled stage KL, 8 windows x 64 cells per step, AdamW LR 1e-4, weight decay 0.01, epsilon 1e-12 (gate 1e-8), clipping 1.

![Loss curves](pilot12/loss.png)

## P12 optimization, interval means

| Steps | Paired draws | ATAC | Scaled stage | Total | Raw KL per paired draw |
| --- | --- | --- | --- | --- | --- |
| 1-100 | 392 | 0.0003137891641 | 0.0001543213938 | 0.0004681105578 | 0.31655843905648406 |
| 101-250 | 562 | 0.0003099836134 | 0.0001494901689 | 0.0004594737823 | 0.3190451713007116 |
| 251-500 | 985 | 0.0003145567414 | 0.0001572268373 | 0.0004717835788 | 0.32642666429672046 |
| 501-1000 | 2051 | 0.0003091385951 | 0.0001576282651 | 0.0004667668602 | 0.32005965488820703 |

## Fixed panel

| Model | Step | Log Pearson | Per-cell | Specificity | Validation ATAC | Train ATAC | Gate | Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen ACESO | 14500 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | — | — |
| Axis | 4000 | 0.1587909162 | 0.1582886577 | 0.0586738959 | 0.0003507920483 | — | — | — |
| P11-C | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | 0 | 0.3611858 |
| P12 | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | 0 | 1 |
| P11-C | 100 | 0.1589722782 | 0.1584812552 | 0.06093430892 | 0.0003507438814 | 0.0003084762138 | 0.005913936 | 0.9514959 |
| P12 | 100 | 0.1588186324 | 0.1583182067 | 0.06067489833 | 0.0003507494985 | 0.0003084783093 | 0.006127687 | 1 |
| P11-C | 250 | 0.1590807885 | 0.1586492807 | 0.06049558893 | 0.000350721064 | 0.0003084556083 | 0.007244676 | 0.9192332 |
| P12 | 250 | 0.1591489315 | 0.1587255597 | 0.06061316282 | 0.0003507182701 | 0.0003084528144 | 0.007251964 | 1 |
| P11-C | 500 | 0.1591568589 | 0.158795163 | 0.06117412448 | 0.0003507136134 | 0.0003084517084 | 0.00796131 | 0.5851262 |
| P12 | 500 | 0.1591827273 | 0.1588129401 | 0.06118433177 | 0.0003507076763 | 0.0003084518248 | 0.007851596 | 1 |
| P11-C | 1000 | 0.1592259109 | 0.1588032544 | 0.06042750925 | 0.0003506971407 | 0.0003084337222 | 0.008227903 | 0.2937606 |
| P12 | 1000 | 0.1590694785 | 0.1586475223 | 0.06041765586 | 0.000350702845 | 0.000308433082 | 0.008182993 | 1 |

## P12 pre-Softplus correction across 64 validation windows

| Step | Within-block RMS | Overall RMS | Fraction varying | Mean range |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |
| 100 | 0.0022593018 | 0.16583796 | 1 | 0.0069948547 |
| 250 | 0.0089326812 | 0.17931104 | 1 | 0.028484091 |
| 500 | 0.011132032 | 0.14298329 | 1 | 0.038940072 |
| 1000 | 0.018111151 | 0.20890804 | 1 | 0.064482741 |

## Fold-4 developmental panel

| Model | Routing | Pearson | Direction accuracy | Slope | RMS log2FC change | Prediction RMS change (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen ACESO | original | 0.51152056 | 0.75732899 | 0.04806967 | — | — |
| Axis-Contrast | original | 0.56654565 | 0.79885993 | 0.10386635 | — | — |
| P11-C | original | 0.51310981 | 0.76140065 | 0.04880826 | 0 | 0 |
| P11-C | same | 0.5132155 ± 0.0000520 | 0.7614007 ± 0.0000000 | 0.0487465 ± 0.0000130 | 0.0007419 ± 0.0000602 | 0.8738671 ± 0.0135630 |
| P11-C | cross | 0.5138989 ± 0.0000489 | 0.7593648 ± 0.0004943 | 0.0488355 ± 0.0000080 | 0.0089314 ± 0.0000352 | 1.0609494 ± 0.0146422 |
| P11-C | cross minus same (0/20 negative r differences) | 0.0006834 ± 0.0000774 | -0.0020358 ± 0.0004943 | 0.0000890 ± 0.0000167 | 0.0081896 ± 0.0000630 | 0.1870823 ± 0.0181570 |
| P12 | original | 0.51299453 | 0.75895765 | 0.04867448 | 0 | 0 |
| P12 | same | 0.5129945 ± 0.0000000 | 0.7589577 ± 0.0000000 | 0.0486745 ± 0.0000000 | 0.0000002 ± 0.0000000 | 0.0000000 ± 0.0000000 |
| P12 | cross | 0.5129945 ± 0.0000000 | 0.7589577 ± 0.0000000 | 0.0486745 ± 0.0000000 | 0.0000002 ± 0.0000000 | 0.0000000 ± 0.0000000 |
| P12 | cross minus same (0/20 negative r differences) | 0.0000000 ± 0.0000000 | 0.0000000 ± 0.0000000 | 0.0000000 ± 0.0000000 | 0.0000000 ± 0.0000000 | 0.0000000 ± 0.0000000 |

Swap values are means ± sample SD over 20 paired index permutations within type. Each pairing swaps 3,020 of 3,086 cells. Only selected indices change. All models use 1,228 peak-type pairs and normalization over 610 fold-4 windows. The Axis checkpoint was selected on this validation metric.

## Runtime

| Model | Trainable adapter parameters | Training seconds for 1000 steps | Training + cache peak GiB | Developmental seconds | Developmental peak GiB |
| --- | --- | --- | --- | --- | --- |
| P11-C | 466501 | 202.406 | 9.905 | 1209.86 | 10.764 |
| P12 | 466501 | 209.09 | 9.905 | 1148.27 | 10.764 |

P12 elapsed including the paired embedding audit 1808.0 seconds. Separate timing for the frozen reference models is unavailable.

## SSA-only cell embedding shuffle

| Model | Step | Top-4 overlap | Token attention RMS change (%) | Prediction RMS change (%) | Delta Log r | Delta per-cell r | Delta specificity | Delta loss | Token weight RMS SD across cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P12 | 0 | 1.0 | 7.3299134 | 0.0 | 0 | 0 | 0 | 0 | 0.00020447671704459935 |
| P12 | 100 | 1.0 | 20.2976265 | 0.2469465 | -2.7269125e-05 | -2.4825335e-05 | -6.5416098e-06 | 1.1641532e-09 | 0.0011318990727886558 |
| P12 | 250 | 1.0 | 44.481905 | 0.2422633 | -9.8198652e-06 | -8.8661909e-06 | 6.1899424e-05 | 2.0372681e-10 | 0.0015276608755812049 |
| P12 | 500 | 1.0 | 31.2682441 | 0.1587862 | -2.7120113e-06 | -5.3048134e-06 | -1.8838793e-05 | 6.9849193e-10 | 0.001292688655667007 |
| P12 | 1000 | 1.0 | 52.7967368 | 0.457044 | -9.5367432e-06 | -7.0184469e-06 | 5.1267445e-05 | -7.5669959e-10 | 0.0021658744663000107 |
| P11-C | 0 | 0.3695515 | 103.1962434 | 0.0 | 0 | 0 | 0 | 0 | - |
| P11-C | 100 | 0.952297 | 24.9809252 | 0.331553 | -3.1933188e-05 | -3.0204654e-05 | 5.6810677e-06 | 1.1641532e-09 | - |
| P11-C | 250 | 0.9189651 | 42.5036682 | 0.2630717 | -1.1786819e-05 | -1.15484e-05 | 5.8297068e-05 | 2.910383e-11 | - |
| P11-C | 500 | 0.5881213 | 87.1761236 | 0.4090493 | -3.6269426e-05 | -3.6105514e-05 | -2.5097281e-05 | 1.6880222e-09 | - |
| P11-C | 1000 | 0.3068668 | 113.2315477 | 2.4015164 | -9.7185373e-05 | -8.4191561e-05 | 2.0157546e-05 | -2.1245796e-09 | - |

Changes are shuffled minus original. The same within-window permutation was applied to SSA inputs only. Readout weights, targets and base logits stayed fixed. Token attention was aligned by genomic token.
