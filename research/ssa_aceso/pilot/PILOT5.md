# FiLM Pilot 5 comparison

Frozen ACESO was scored once per job on the same cached examples. All four frozen baselines matched. Pilot 5 used the fixed Pilot 3 scale with a zero-initialized FiLM projection. The readout remained cell-conditioned.

![Loss changes from frozen ACESO](pilot5-loss.png)

| Step | Model | Log Pearson | Per-cell Pearson | Specificity r | Validation loss | Training loss | Gate | Top-4 Jaccard |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | Frozen ACESO | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | — | — |
| 0 | Pilot 2 | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 0.94122 |
| 0 | Pilot 3 | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 0.361186 |
| 0 | Pilot 4 · B-SSA | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 1.0 |
| 0 | Pilot 5 · FiLM | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 0.361186 |
| 100 | Pilot 2 | 0.158784866 | 0.158500254 | 0.059052069 | 0.000350802322 | 0.000308538816 | 0.00732888 | 0.940764 |
| 100 | Pilot 3 | 0.158787370 | 0.158502698 | 0.059056610 | 0.000350802089 | 0.000308538729 | 0.0073911 | 0.364966 |
| 100 | Pilot 4 · B-SSA | 0.158784837 | 0.158500239 | 0.059052121 | 0.000350802264 | 0.000308538845 | 0.00735135 | 1.0 |
| 100 | Pilot 5 · FiLM | 0.158787370 | 0.158502698 | 0.059056606 | 0.000350802089 | 0.000308538729 | 0.00739111 | 0.364962 |
| 250 | Pilot 2 | 0.159062892 | 0.158688396 | 0.060107976 | 0.000350751216 | 0.000308505725 | 0.02220007 | 0.928021 |
| 250 | Pilot 3 | 0.159082249 | 0.158704564 | 0.060143024 | 0.000350749586 | 0.000308505201 | 0.02229358 | 0.498892 |
| 250 | Pilot 4 · B-SSA | 0.159069717 | 0.158695012 | 0.060097475 | 0.000350751012 | 0.000308506016 | 0.0221233 | 1.0 |
| 250 | Pilot 5 · FiLM | 0.159082234 | 0.158704549 | 0.060143016 | 0.000350749528 | 0.000308505172 | 0.02229343 | 0.498947 |
| 500 | Pilot 2 | 0.159128249 | 0.158676535 | 0.061026555 | 0.000350723480 | 0.000308477494 | 0.03059349 | 0.986138 |
| 500 | Pilot 3 | 0.159074768 | 0.158635989 | 0.061013043 | 0.000350725546 | 0.000308477640 | 0.03070473 | 0.668229 |
| 500 | Pilot 4 · B-SSA | 0.159100980 | 0.158656180 | 0.061017703 | 0.000350724615 | 0.000308476941 | 0.03086107 | 1.0 |
| 500 | Pilot 5 · FiLM | 0.159074754 | 0.158635974 | 0.061012674 | 0.000350725546 | 0.000308477640 | 0.03070498 | 0.668144 |
| 1000 | Pilot 2 | 0.159031466 | 0.158578053 | 0.060974125 | 0.000350721588 | 0.000308472489 | 0.03276104 | 0.992785 |
| 1000 | Pilot 3 | 0.158980995 | 0.158544779 | 0.060979702 | 0.000350724091 | 0.000308473827 | 0.03321354 | 0.686929 |
| 1000 | Pilot 4 · B-SSA | 0.159064516 | 0.158617973 | 0.060933530 | 0.000350722112 | 0.000308466668 | 0.03481821 | 1.0 |
| 1000 | Pilot 5 · FiLM | 0.158986017 | 0.158549100 | 0.060985278 | 0.000350723509 | 0.000308473391 | 0.03320529 | 0.689549 |

| Model | Cached baseline evaluation (s) | Seconds per update | Seconds through step 1000 evaluation | Peak GiB |
|---|---:|---:|---:|---:|
| Pilot 2 | 5.08 | 0.19722 | 585.17 | 9.905 |
| Pilot 3 | 4.88 | 0.19448 | 584.60 | 9.905 |
| Pilot 4 · B-SSA | 5.00 | 0.19989 | 606.15 | 9.905 |
| Pilot 5 · FiLM | 4.84 | 0.19525 | 603.66 | 9.905 |

Times through the final evaluation include startup, extraction, smoke checks and cached baseline scoring. Later diagnostics and queue time are excluded. Loss curves compare the same fixed examples at every checkpoint. Lower is better.

Training draws, frozen model digests and evaluation manifests matched across all runs. Pilot 5 replay requires SSA(film=True) and query_scale = 4.002770972681434.

## FiLM on fixed validation examples

|Step|Mean absolute gamma|RMS gamma|Mean within-window SD across cells|
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 100 | 3.539001e-07 | 5.686282e-07 | 9.593985e-08 |
| 250 | 7.079369e-06 | 1.090507e-05 | 1.065452e-06 |
| 500 | 2.279367e-05 | 3.320857e-05 | 3.515177e-06 |
| 1000 | 5.522087e-05 | 8.49412e-05 | 8.861727e-06 |

## Cell permutation within the SSA branch

Changes equal shuffled minus original. Pilot 4 is invariant by construction and was not rerun.

|Step|Pilot|Log Pearson|Per-cell Pearson|Specificity r|Validation loss|
|---:|---|---:|---:|---:|---:|
| 0 | 2 | +0 | +0 | +0 | +0 |
| 0 | 3 | +0 | +0 | +0 | +0 |
| 0 | 5 | +0 | +0 | +0 | +0 |
| 250 | 2 | +3.01003e-06 | +2.16067e-06 | +8.61287e-06 | -3.49246e-10 |
| 250 | 3 | -1.32173e-05 | -1.56164e-05 | +1.05351e-05 | +5.82077e-11 |
| 250 | 5 | -1.32322e-05 | -1.56164e-05 | +1.05351e-05 | +1.16415e-10 |
| 500 | 2 | +1.47521e-06 | +1.47521e-06 | -1.02818e-06 | -5.82077e-11 |
| 500 | 3 | +1.12504e-05 | +4.15742e-06 | +2.58833e-05 | -9.8953e-10 |
| 500 | 5 | +1.13547e-05 | +4.23193e-06 | +2.63974e-05 | -1.01863e-09 |
| 1000 | 2 | -1.20699e-06 | -1.2517e-06 | -2.23517e-08 | +2.91038e-11 |
| 1000 | 3 | -2.25604e-05 | -3.20077e-05 | -1.2029e-05 | +2.06637e-09 |
| 1000 | 5 | -2.68072e-05 | -3.83854e-05 | -2.21841e-05 | +2.38651e-09 |

## Pilot 5 routing

DNA-only and cell-only scores exclude the interaction. Centered cross-cell SD includes both the additive and interaction terms. The rank reversal fraction compares the fourth and fifth candidates of one cell under another cell’s scores.

| Step | qdna | qcell | cos_combined | cos_cell | sd_dna | sd_cell | sd_interaction | sd_centered | margin | reversal | dna_match | cell_match | cell |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.00277 | 4.00277 | 0.729158 | 0.421792 | 0.0163447 | 0.0251507 | 0 | 0.0154468 | 0.00755222 | 0.423823 | 0.289668 | 0.447623 | 0.299475 |
| 250 | 4.00277 | 4.00277 | 0.72963 | 0.42196 | 0.0205989 | 0.0267242 | 1.77957e-06 | 0.0154093 | 0.0130945 | 0.385558 | 0.476182 | 0.517875 | 0.335964 |
| 500 | 4.00277 | 4.00277 | 0.731292 | 0.422626 | 0.0354084 | 0.0295548 | 4.66354e-06 | 0.0156136 | 0.0250382 | 0.3033 | 0.681087 | 0.549764 | 0.392478 |
| 1000 | 4.00277 | 4.00277 | 0.731901 | 0.42262 | 0.0414034 | 0.0307456 | 9.13504e-06 | 0.0166813 | 0.0293308 | 0.287533 | 0.70099 | 0.534612 | 0.380865 |

## Interpretation

At step 1,000, Pilot 5 exceeded Pilot 3 by 0.00000502 in Log Pearson, 0.00000432 in per-cell Pearson and 0.00000558 in specificity r. The differences varied across checkpoints. The FiLM interaction score SD was 0.030% of the additive cell score SD. The extra multiplicative term stayed small relative to the additive terms in this run. One seed and one permutation per window do not establish a reliable predictive advantage.

Job 56589307 completed in 632 allocated seconds including diagnostics. The [training log](metrics-56589307.jsonl) and [diagnostic results](diagnostic-56589307.json) include all recorded checkpoints. All four unpermuted diagnostic evaluations reproduced the logged metrics exactly.
