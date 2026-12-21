# Pilot 2 and Pilot 3

Training RMS 5.83236945, normalized sum RMS 1.45708298, fixed scale 4.00277097.

Pilot 2 first and Pilot 3 second in each column.

| Step | val_pearson_log | val_pearson_per_cell | val_spec_r | val_loss | train_loss | gate | Jaccard |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.15875952 / 0.15875952 | 0.15847985 / 0.15847985 | 0.058980722 / 0.058980722 | 0.00035081035 / 0.00035081035 | 0.00030854339 / 0.00030854339 | 0 / 0 | 0.94121981 / 0.36118576 |
| 100 | 0.15878487 / 0.15878737 | 0.15850025 / 0.1585027 | 0.059052069 / 0.05905661 | 0.00035080232 / 0.00035080209 | 0.00030853882 / 0.00030853873 | 0.0073288805 / 0.0073911026 | 0.94076437 / 0.36496615 |
| 250 | 0.15906289 / 0.15908225 | 0.1586884 / 0.15870456 | 0.060107976 / 0.060143024 | 0.00035075122 / 0.00035074959 | 0.00030850573 / 0.0003085052 | 0.022200068 / 0.022293583 | 0.92802054 / 0.49889165 |
| 500 | 0.15912825 / 0.15907477 | 0.15867653 / 0.15863599 | 0.061026555 / 0.061013043 | 0.00035072348 / 0.00035072555 | 0.00030847749 / 0.00030847764 | 0.030593488 / 0.030704727 | 0.98613822 / 0.66822851 |
| 1000 | 0.15903147 / 0.158981 | 0.15857805 / 0.15854478 | 0.060974125 / 0.060979702 | 0.00035072159 / 0.00035072409 | 0.00030847249 / 0.00030847383 | 0.032761045 / 0.033213541 | 0.99278522 / 0.68692851 |

| Step | pre_dna | pre_cell | qdna | qcell | cos_combined | cos_cell |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.6794776 / 5.6794776 | 0.20263981 / 0.20263981 | 5.6794776 / 4.0027709 | 0.20263981 / 4.0027704 | 0.99921963 / 0.7291584 | 0.42179163 / 0.42179163 |
| 250 | 5.6834743 / 5.6794799 | 0.20258829 / 0.20259624 | 5.6834743 / 4.0027709 | 0.20258829 / 4.0027704 | 0.99921983 / 0.72961704 | 0.42179574 / 0.42195611 |
| 500 | 5.9682666 / 5.6448162 | 0.20253942 / 0.20261033 | 5.9682666 / 4.0027709 | 0.20253942 / 4.0027704 | 0.9992924 / 0.73127497 | 0.42183529 / 0.42262416 |
| 1000 | 7.1247643 / 5.2267148 | 0.20241509 / 0.2026066 | 7.1247643 / 4.0027709 | 0.20241509 / 4.0027704 | 0.99950576 / 0.73236502 | 0.42166872 / 0.42280469 |

| Step | sd_dna | sd_cell | sd_total | sd_across_cells | sd_centered | margin | pair_sd | reversal |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.022588949 / 0.016344742 | 0.0012709853 / 0.025150687 | 0.022620359 / 0.031096038 | 0.0061201403 / 0.1220478 | 0.00078183204 / 0.015446765 | 0.0028059052 / 0.0075522222 | 0.00085404596 / 0.024417046 | 0.1057252 / 0.42382343 |
| 250 | 0.027626584 / 0.020595815 | 0.0012832287 / 0.026723563 | 0.028131224 / 0.040259513 | 0.0061438602 / 0.12539008 | 0.00078313849 / 0.015409263 | 0.0048721408 / 0.013091253 | 0.0014634889 / 0.024885962 | 0.13537125 / 0.38552278 |
| 500 | 0.08651358 / 0.035424029 | 0.0013348122 / 0.029556722 | 0.087355318 / 0.05922144 | 0.0065554477 / 0.13485024 | 0.00079490543 / 0.015613065 | 0.03890854 / 0.025044059 | 0.0012020854 / 0.023341164 | 0.031064835 / 0.30325502 |
| 1000 | 0.21432553 / 0.040961027 | 0.0015318519 / 0.030621186 | 0.21538653 / 0.065375908 | 0.0082142699 / 0.15911228 | 0.00088623762 / 0.016639312 | 0.10325818 / 0.029065918 | 0.0011701382 / 0.023292919 | 0.017095979 / 0.28816997 |

| Step | original | dna_match | cell_match | dna | cell |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.94121978 / 0.36118574 | 0.9476832 / 0.28966812 | 0.087057527 / 0.44762321 | 1 / 1 | 0.29947463 / 0.29947463 |
| 250 | 0.92802056 / 0.49889164 | 0.92835729 / 0.47611603 | 0.22992785 / 0.51787335 | 1 / 1 | 0.3042485 / 0.33596132 |
| 500 | 0.98613823 / 0.6682285 | 0.98807171 / 0.68109978 | 0.38342112 / 0.54982406 | 1 / 1 | 0.32153949 / 0.39257288 |
| 1000 | 0.99278528 / 0.6869285 | 0.99268969 / 0.69770735 | 0.41757117 / 0.53503718 | 1 / 1 | 0.34281173 / 0.37996325 |

Permutation changes (shuffled minus original)

| Step | val_pearson_log | val_pearson_per_cell | val_spec_r | val_loss |
|---:|---:|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 250 | 3.0100346e-06 / -1.321733e-05 | 2.1606684e-06 / -1.5616417e-05 | 8.6128712e-06 / 1.0535121e-05 | -3.4924597e-10 / 5.8207661e-11 |
| 500 | 1.475215e-06 / 1.1250377e-05 | 1.475215e-06 / 4.157424e-06 | -1.0281801e-06 / 2.5883317e-05 | -5.8207661e-11 / -9.8953024e-10 |
| 1000 | -1.2069941e-06 / -2.2560358e-05 | -1.2516975e-06 / -3.2007694e-05 | -2.2351742e-08 / -1.2028962e-05 | 2.910383e-11 / 2.066372e-09 |

Pilot 2 averaged 0.197217 seconds per step and reached step 1000 with evaluation at 585.17 seconds.

Pilot 3 averaged 0.194483 seconds per step and reached step 1000 with evaluation at 584.60 seconds.


## Interpretation and reproducibility

Job 56583157 used the same initial parameters, frozen ACESO fingerprint, validation examples, and all 8,000 training draws as job 56574081. The scale was calibrated once across 256 epoch-zero training windows, 64 sampled cells each and 96 blocks per window. For checkpoint replay, set `net.query_scale = 4.002770972681434` after creating SSA. This fixed scalar is recorded in [the calibration event](metrics-56583157.jsonl) separately from the learned state. The original unnormalized behavior is the default for prior checkpoints.

The final DNA and cell score SD ratio fell from 139.9 to 1.34. Different cells selected more distinct chunks, with final cross-cell Jaccard falling from 0.9928 to 0.6869. Log Pearson and per-cell Pearson were slightly lower at step 1000, and specificity r slightly higher. The final permutation reduced both Pearson scores, but the direction varied across checkpoints. These data show a routing change without a consistent predictive gain.

Raw validation norms were unchanged at 52.9961 per DNA token, 52.6879 per mean DNA block and 1.0000 per cell state. The pre columns are unnormalized projected norms. Query columns include the fixed scale. Score SDs use the original four-head average. Centered SD removes each cell's mean across candidate chunks. Reversal measures how often another cell strictly reverses the reference fourth and fifth candidates. The original, DNA and cell columns give cross-cell Jaccard. Match columns compare each reduced query against the full route. [Detailed evaluation records](diagnostic-56583157.json) include absolute shuffled metrics.

Slurm time was 598 seconds for Pilot 2 plus 154 seconds for its separate diagnostic, and 613 seconds for Pilot 3 including diagnostics reusing cached validation features. Peak allocated GPU memory was 9.905 GiB in both training jobs.
