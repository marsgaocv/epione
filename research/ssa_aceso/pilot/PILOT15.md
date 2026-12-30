# Pilot 15 | run-57100934

P15 loaded the step-1,000 P13-A readout from job 57086898. Its fixed-panel predictions were evaluated with the same readout path and all five logged metrics matched at the boundary. The original checkpoint contained only weights. P15 restarted AdamW moments, the 200-step warmup, linear decay and seed-0 dropout stream. Dropout was disabled during warmup. Peak weight and bias learning rates were 4e-4 and 2e-4, with decay 1e-6 on weights only, epsilon 1e-8 and clipping at 1. All 1,000 step learning rates matched P13-A. Both P14 and P15 replayed the original 8,000 window draws including 3,990 stage pairs. An uninterrupted run would have different optimizer history, sampling and RNG state.

Only the 1,937,281 readout parameters trained. The original frozen parameters passed version and fingerprint checks. Validation used the 64-window panel and 610 developmental fold-4 windows (1,228 peak-type observations). No routing swaps apply to P15.

![Loss curves](pilot15/loss.png)

## Fixed panel

| Model | Cumulative step | Log Pearson | Per-cell | Specificity | Validation ATAC | Training ATAC |
| --- | --- | --- | --- | --- | --- | --- |
| P13-A | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 |
| P13-A | 100 | 0.1563344896 | 0.1558890939 | 0.04397938401 | 0.0003513303818 | 0.0003091435647 |
| P13-A | 250 | 0.1537486315 | 0.1533703506 | 0.0471130684 | 0.0003518751473 | 0.0003093099804 |
| P13-A | 500 | 0.1583439559 | 0.1578779519 | 0.05024373159 | 0.000351132825 | 0.0003088208323 |
| P13-A | 1000 | 0.1586199701 | 0.1581854224 | 0.06001181901 | 0.0003508091613 | 0.0003084393102 |
| P13-B | 0 | 0.1587595195 | 0.1584798545 | 0.05898072198 | 0.0003508103546 | 0.0003085433855 |
| P13-B | 100 | 0.1563714743 | 0.1559184492 | 0.04400767013 | 0.0003513252886 | 0.0003091286053 |
| P13-B | 250 | 0.1537410915 | 0.1533634812 | 0.04705670848 | 0.000351882918 | 0.0003093160631 |
| P13-B | 500 | 0.1582853198 | 0.1578251123 | 0.05022013187 | 0.0003511374234 | 0.0003088169033 |
| P13-B | 1000 | 0.1586015224 | 0.1581656337 | 0.05993020907 | 0.0003508080263 | 0.0003084385535 |
| P14 | 1000 | 0.1586199701 | 0.1581854224 | 0.06001181901 | 0.0003508091613 | 0.0003084393102 |
| P14 | 1100 | 0.1586236507 | 0.1581891626 | 0.06002476066 | 0.0003508081136 | 0.0003084389609 |
| P14 | 1250 | 0.1586161107 | 0.158196792 | 0.06033756956 | 0.0003507811052 | 0.0003084387572 |
| P14 | 1500 | 0.1586893052 | 0.1582894623 | 0.06028364226 | 0.0003507772926 | 0.0003084285418 |
| P14 | 2000 | 0.1586595476 | 0.1582314223 | 0.06019491702 | 0.0003507911752 | 0.0003084329655 |
| P15 | 1000 | 0.1586199701 | 0.1581854224 | 0.06001181901 | 0.0003508091613 | 0.0003084393102 |
| P15 | 1100 | 0.15907076 | 0.1586118639 | 0.05771852657 | 0.0003508443478 | 0.0003085896024 |
| P15 | 1250 | 0.1550934166 | 0.1546880305 | 0.05093527585 | 0.0003514269483 | 0.0003090142854 |
| P15 | 1500 | 0.1570870578 | 0.1566702127 | 0.05118562281 | 0.0003511274699 | 0.0003087216173 |
| P15 | 2000 | 0.1587222368 | 0.158263132 | 0.05963891372 | 0.0003507761576 | 0.0003083955671 |
| Axis-Contrast | 4000 | 0.1587909162 | 0.1582886577 | 0.0586738959 | 0.0003507920483 | - |

## Developmental validation

| Model | Log2FC Pearson | Direction accuracy | OLS slope |
| --- | --- | --- | --- |
| P13-A | 0.537353252 | 0.775244300 | 0.052897542 |
| P13-B | 0.537548562 | 0.775244300 | 0.052889282 |
| P14 | 0.537913496 | 0.776872964 | 0.053132000 |
| P15 | 0.543659031 | 0.775244300 | 0.057141624 |
| Axis-Contrast | 0.566545646 | 0.798859935 | 0.103866351 |

## Objective interval means

| Model | Phase steps | ATAC | Scaled stage | Total | Raw KL per paired draw |
| --- | --- | --- | --- | --- | --- |
| P13-A | 1-100 | 0.0003137821492 | 0.0001543097332 | 0.0004680918824 | 0.31650592 |
| P13-A | 101-250 | 0.0003104450337 | 0.0001497091455 | 0.0004601541791 | 0.31929711 |
| P13-A | 251-500 | 0.0003152383082 | 0.0001575559785 | 0.0004727942867 | 0.32664383 |
| P13-A | 501-1000 | 0.0003093868461 | 0.0001577463631 | 0.0004671332093 | 0.32019055 |
| P13-B | 1-100 | 0.000313782486 | 0.0001543099437 | 0.0004680924298 | 0.316505 |
| P13-B | 101-250 | 0.0003104427402 | 0.0001497078017 | 0.0004601505419 | 0.3192934 |
| P13-B | 251-500 | 0.0003152315537 | 0.0001575525639 | 0.0004727841176 | 0.32664237 |
| P13-B | 501-1000 | 0.000309384631 | 0.0001577447445 | 0.0004671293755 | 0.3201914 |
| P14 | 1-100 | 0.0003137003801 | 0.0001542680182 | 0.0004679683983 | 0.31625854 |
| P14 | 101-250 | 0.000309911325 | 0.0001494459441 | 0.0004593572691 | 0.31878478 |
| P14 | 251-500 | 0.000314488347 | 0.0001571690877 | 0.0004716574347 | 0.32611149 |
| P14 | 501-1000 | 0.000309108488 | 0.0001575939308 | 0.0004667024188 | 0.31985279 |
| P15 | 1-100 | 0.0003137374135 | 0.0001542898142 | 0.0004680272277 | 0.3161736 |
| P15 | 101-250 | 0.00031029606 | 0.000149618096 | 0.000459914156 | 0.31881993 |
| P15 | 251-500 | 0.0003150994932 | 0.000157470631 | 0.0004725701242 | 0.32605575 |
| P15 | 501-1000 | 0.0003093624359 | 0.0001577226714 | 0.0004670851073 | 0.32001647 |

## Single L40S resources

| Model | Phase trainable | Phase steps/s | Train peak GiB | Cumulative training GPU s | Inference mean ms | Median ms | Inference peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P13-A | 1937281 | 17.769 | 1.699 | 56.279 | 760.521 | 760.594 | 9.873 |
| P13-B | 2403782 | 4.734 | 2.907 | 211.219 | 766.441 | 766.49 | 9.875 |
| P14 | 466501 | 4.858 | 2.842 | 262.137 | 766.436 | 766.497 | 9.875 |
| P15 | 1937281 | 17.569 | 1.706 | 113.197 | 760.952 | 761.045 | 9.873 |
| Axis-Contrast | - | - | - | - | 760.806 | 760.854 | 9.873 |

Cumulative training time includes P13-A once for each two-phase path. The phase rate uses the synchronized training loop (eight windows per optimizer step). Per-model end-to-end GPU totals for P13-A and P13-B are unavailable because extraction and developmental evaluation were shared. Axis-Contrast training costs are unavailable. The official model was selected on this validation metric.

Inference used the same L40S, 524,288 bp input, one forward strand, 64 cells, BF16 autocast, five warmups and 64 fixed validation windows with CUDA synchronization. Includes backbone and readout, excludes input transfer and scoring. Training peaks exclude feature extraction and evaluation.

P15 used 0.3838 GPU-hours through evaluation and 0.4612 including the five-model benchmark. Developmental evaluation took 934.77 seconds and peaked at 10.172 GiB. P14 used 0.4937 GPU-hours through evaluation, including 40 routing swaps.

