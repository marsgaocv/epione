# Pilot 11-B | run-57072462

P7 replay job 57072340 used the corrected P11-A evaluator and the full Pilot 10 panel. The maximum absolute error across the original and 40 swapped log2FC vectors was 8.7381131e-07. Aggregate tolerance was 1e-7.

The four outputs of a zero-initialized linear map of each 32 bp DNA vector are shared over four groups of 384 output channels. Each factor is one plus tanh of that output. The gated P7 update is scaled elementwise before the fixed readout. Groupwise readout contraction is algebraically equivalent and avoids a cell-by-bin-by-feature tensor. Retrieval remains at 2,048 bp. All shared initial tensors, all 8,000 window draws and the frozen fingerprint were checked. The sole training loss is the original ATAC objective.

## P7 replay

| Source | Pearson | Direction | OLS slope |
| --- | --- | --- | --- |
| reference | 0.5116519579226556 | 0.754071661237785 | 0.048168640984673584 |
| actual | 0.5116519807742234 | 0.754071661237785 | 0.04816864252850424 |

## Fixed panel

| Model | Step | Log Pearson | Per-cell | Specificity | Validation ATAC | Train ATAC | Gate | Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage A | 14500 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | — | — |
| Axis | 4000 | 0.1587909162 | 0.1582886577 | 0.0586738959 | 0.0003507920483 | — | — | — |
| P7 | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | 0 | 0.3611858 |
| P11-A | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | 0 | 0.3611858 |
| P11-B | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 | 0 | 0.3611858 |
| P7 | 100 | 0.1589692533 | 0.1585286707 | 0.06097947061 | 0.0003507261572 | 0.0003084782802 | 0.005915463 | 0.9858364 |
| P11-A | 100 | 0.1591338217 | 0.1586858034 | 0.06087237969 | 0.0003507529036 | 0.0003084928903 | 0.005622367 | 0.9289575 |
| P11-B | 100 | 0.1591983438 | 0.1587815881 | 0.06093204021 | 0.0003507088113 | 0.0003084536875 | 0.005517055 | 0.9893757 |
| P7 | 250 | 0.1593309343 | 0.1588976085 | 0.0600624308 | 0.0003507069196 | 0.0003084606142 | 0.007878404 | 0.9324278 |
| P11-A | 250 | 0.1589488387 | 0.1585007906 | 0.06101543456 | 0.0003507347428 | 0.0003084805212 | 0.007068146 | 0.517241 |
| P11-B | 250 | 0.1593339443 | 0.158933565 | 0.05991914496 | 0.0003507216461 | 0.0003084501659 | 0.006987852 | 0.9900652 |
| P7 | 500 | 0.1593307555 | 0.1589508951 | 0.06083956733 | 0.000350707327 | 0.0003084545606 | 0.007370105 | 0.9126035 |
| P11-A | 500 | 0.1590418518 | 0.1586170793 | 0.06122903526 | 0.0003507203946 | 0.0003084769996 | 0.008577299 | 0.6754572 |
| P11-B | 500 | 0.1593663096 | 0.1589987129 | 0.06079980358 | 0.0003507076181 | 0.0003084271739 | 0.007104216 | 0.9684237 |
| P7 | 1000 | 0.1593735963 | 0.1589937657 | 0.06084226817 | 0.000350719085 | 0.000308456074 | 0.009185893 | 0.4898994 |
| P11-A | 1000 | 0.159083724 | 0.1586281359 | 0.06029754505 | 0.0003507087822 | 0.0003084623895 | 0.00907242 | 0.3236363 |
| P11-B | 1000 | 0.1593319476 | 0.1589794457 | 0.06052080169 | 0.0003507164656 | 0.0003084155614 | 0.009351 | 0.9432734 |

## Pre-Softplus correction across 64 validation windows

| Step | Within-block RMS | Overall RMS | Fraction varying | Mean range |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |
| 100 | 0.0038326293 | 0.14924175 | 1 | 0.0093954066 |
| 250 | 0.011677646 | 0.19680347 | 1 | 0.032730952 |
| 500 | 0.016188712 | 0.14698392 | 1 | 0.056290843 |
| 1000 | 0.038547122 | 0.20955049 | 1 | 0.13459575 |

## Fold-4 developmental panel

| Model | Routing | Pearson | Direction accuracy | Slope | RMS log2FC change | Prediction RMS change (%) |
| --- | --- | --- | --- | --- | --- | --- |
| StageA | original | 0.51152056 | 0.75732899 | 0.04806967 | — | — |
| Contrast | original | 0.56654565 | 0.79885993 | 0.10386635 | — | — |
| P7 | original | 0.51165196 | 0.75407166 | 0.04816864 | 0 | 0 |
| P7 | same | 0.5116414 ± 0.0000353 | 0.7541938 ± 0.0003985 | 0.0481767 ± 0.0000023 | 0.0004513 ± 0.0000484 | 0.2456768 ± 0.0035720 |
| P7 | cross | 0.5112162 ± 0.0000352 | 0.7569625 ± 0.0004156 | 0.0480981 ± 0.0000033 | 0.0034361 ± 0.0000375 | 0.2556119 ± 0.0034569 |
| P7 | cross minus same (20/20 negative r differences) | -0.0004251 ± 0.0000552 | 0.0027687 ± 0.0005542 | -0.0000785 ± 0.0000046 | 0.0029848 ± 0.0000579 | 0.0099351 ± 0.0043216 |
| P11-A | original | 0.51125860 | 0.76058632 | 0.04821497 | 0 | 0 |
| P11-A | same | 0.5113342 ± 0.0000970 | 0.7603013 ± 0.0005463 | 0.0481923 ± 0.0000164 | 0.0008006 ± 0.0000623 | 0.2153469 ± 0.0050468 |
| P11-A | cross | 0.5108873 ± 0.0000492 | 0.7621743 ± 0.0008133 | 0.0481713 ± 0.0000103 | 0.0031899 ± 0.0000564 | 0.2190031 ± 0.0036636 |
| P11-A | cross minus same (20/20 negative r differences) | -0.0004469 ± 0.0000884 | 0.0018730 ± 0.0010925 | -0.0000209 ± 0.0000187 | 0.0023894 ± 0.0000795 | 0.0036562 ± 0.0071913 |
| P11-B | original | 0.51220066 | 0.75570033 | 0.04802416 | 0 | 0 |
| P11-B | same | 0.5122014 ± 0.0000004 | 0.7557003 ± 0.0000000 | 0.0480244 ± 0.0000001 | 0.0000076 ± 0.0000008 | 0.0087697 ± 0.0001545 |
| P11-B | cross | 0.5121928 ± 0.0000003 | 0.7557003 ± 0.0000000 | 0.0480235 ± 0.0000000 | 0.0000677 ± 0.0000007 | 0.0093876 ± 0.0000941 |
| P11-B | cross minus same (20/20 negative r differences) | -0.0000086 ± 0.0000004 | 0.0000000 ± 0.0000000 | -0.0000009 ± 0.0000001 | 0.0000601 ± 0.0000008 | 0.0006179 ± 0.0001926 |

Swap values are means ± sample SD over 20 paired index permutations within type. Each pairing swaps 3,020 of 3,086 cells. Only selected indices change. All models use 1,228 peak-type pairs and normalization over 610 fold-4 windows. The Axis checkpoint was selected on this validation metric.

## Runtime

| Model | Trainable adapter parameters | Training seconds for 1000 steps | Training + cache peak GiB | Developmental seconds | Developmental peak GiB |
| --- | --- | --- | --- | --- | --- |
| P7 | 460353 | 196.694 | 9.905 | 1104.83 | 10.619 |
| P11-A | 460353 | 202.732 | 9.905 | 1150.0 | 10.619 |
| P11-B | 466501 | 201.475 | 9.905 | 1149.72 | 10.764 |

P11-B elapsed through both evaluations 1729.0 seconds. The two fixed decoders have no trainable adapter parameters. Independent training resource logs for those decoders are outside the pilot timing protocol.
