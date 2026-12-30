# Pilot 11-A stage contrast

Training job run-57066175. The developmental evaluator stopped at setup due to an extra readout index. The corrected evaluation resumed from step 1,000 in run-57070296 without retraining. The 14,500-step mouse ACESO decoder and its readout were frozen. Pilot 7 weights at step zero, fixed scale, 256 training windows, 64 validation windows, seed 0, 64 cells per window, eight windows per update and 1,000 updates were preserved. AdamW used 1e-4 learning rate, 0.01 decay, 1e-12 epsilon except 1e-8 for the gate, and norm clipping at 1.

The archived GSE205117 stage-only and axis trainers have identical within_kl functions. Section 1.6 of REPRODUCE_model_training.md and the archived run logs confirm 127 eligible stage triples. The manuscript text was unavailable for independent verification. The published Axis-Contrast comparator also used RNA axes. Pilot 11-A used only developmental stage.

A deterministic (0, epoch, window index, 7919) stream assigned a 50% contrast probability on each window visit. It kept Pilot 7's epoch-dependent draws on ordinary visits. On 3990 of 8,000 visits it instead drew one of 127 eligible type and ordered stage pairs uniformly and sampled 32 distinct nuclei per stage without replacement. Both groups received the same ATAC objective. No extra examples were added.

The original trainer sums each half across cells and 32 adjacent bins (1,024 bp), rescales each predicted half to its observed window total, then computes insertion-weighted KL of the observed early/late split against predicted shares. On paired windows the multiplier is detached ATAC divided by detached KL floored at 1e-6. The original in-place ATAC epsilon is applied to local copies before KL. Reported ATAC and stage contributions average over all eight windows, with zero stage contribution on ordinary visits. Raw KL averages only over paired visits.


## Fixed panels

| Model | Step | Log Pearson | Per-cell Pearson | Specificity r | Validation ATAC | Train panel ATAC | Gate | Cross-cell Jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen | 14500 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00035081035458 | 0.00030854338547 | — | — |
| Axis-Contrast | 4000 | 0.1587909162 | 0.15828865767 | 0.058673895895 | 0.00035079204827 | — | — | — |
| P7 | 0 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00035081035458 | 0.00030854338547 | 0.0000000 | 0.3611858 |
| P11-A | 0 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00035081035458 | 0.00030854338547 | 0.0000000 | 0.3611858 |
| P7 | 100 | 0.1589692533 | 0.15852867067 | 0.060979470611 | 0.00035072615719 | 0.0003084782802 | 0.0059155 | 0.9858364 |
| P11-A | 100 | 0.15913382173 | 0.15868580341 | 0.06087237969 | 0.00035075290361 | 0.00030849289033 | 0.0056224 | 0.9289575 |
| P7 | 250 | 0.15933093429 | 0.15889760852 | 0.060062430799 | 0.00035070691956 | 0.00030846061418 | 0.0078784 | 0.9324278 |
| P11-A | 250 | 0.15894883871 | 0.1585007906 | 0.061015434563 | 0.00035073474282 | 0.0003084805212 | 0.0070681 | 0.5172410 |
| P7 | 500 | 0.15933075547 | 0.15895089507 | 0.060839567333 | 0.00035070732702 | 0.00030845456058 | 0.0073701 | 0.9126035 |
| P11-A | 500 | 0.15904185176 | 0.15861707926 | 0.061229035258 | 0.00035072039464 | 0.00030847699963 | 0.0085773 | 0.6754572 |
| P7 | 1000 | 0.15937359631 | 0.15899376571 | 0.060842268169 | 0.00035071908496 | 0.00030845607398 | 0.0091859 | 0.4898994 |
| P11-A | 1000 | 0.15908372402 | 0.15862813592 | 0.060297545046 | 0.00035070878221 | 0.00030846238951 | 0.0090724 | 0.3236363 |

## Training objective by interval

| Steps | Paired visits | ATAC | Raw KL | Scaled stage | Total |
| --- | --- | --- | --- | --- | --- |
| 1–100 | 392 | 0.0003137959 | 0.3165590277 | 0.0001543264655 | 0.0004681223655 |
| 101–250 | 562 | 0.0003100050747 | 0.3190968105 | 0.0001494984419 | 0.0004595035166 |
| 251–500 | 985 | 0.0003145776951 | 0.3264445633 | 0.0001572338934 | 0.0004718115885 |
| 501–1000 | 2051 | 0.0003091658218 | 0.3200673849 | 0.0001576421509 | 0.0004668079727 |
| 1–1000 | 3990 | 0.0003111076859 | 0.3211603127 | 0.0001559869617 | 0.0004670946475 |

## Developmental fold-4 evaluation

| Model | Pearson r | Direction accuracy | OLS slope |
| --- | --- | --- | --- |
| StageA | 0.51152056 | 0.75732899 | 0.04806967 |
| P7 | 0.51165196 | 0.75407166 | 0.04816864 |
| P11A | 0.51125860 | 0.76058632 | 0.04821497 |
| Contrast | 0.56654565 | 0.79885993 | 0.10386635 |

Pilot 10 job 56756065 supplies the other three rows. All use the same 610 fold-4 windows, both strands, 3,086 cells and 1,228 peak-type pairs. Normalization is restricted to the fold-4 panel. Both SSA adapters use step 1,000. The 4,000-step axis decoder was selected on this validation metric.

## Paired index swaps, mean ± sample SD

| Model | Routing | Pearson r | Direction accuracy | Slope | RMS log2FC change | Prediction RMS change (%) |
| --- | --- | --- | --- | --- | --- | --- |
| P7 | Original | 0.51165196 | 0.75407166 | 0.04816864 | 0 | 0 |
| P7 | Same | 0.5116414 ± 0.0000353 | 0.7541938 ± 0.0003985 | 0.0481767 ± 0.0000023 | 0.0004513 ± 0.0000484 | 0.2456768 ± 0.0035720 |
| P7 | Cross | 0.5112162 ± 0.0000352 | 0.7569625 ± 0.0004156 | 0.0480981 ± 0.0000033 | 0.0034361 ± 0.0000375 | 0.2556119 ± 0.0034569 |
| P7 | Cross minus same | -0.0004251 ± 0.0000552 | 0.0027687 ± 0.0005542 | -0.0000785 ± 0.0000046 | 0.0029848 ± 0.0000579 | 0.0099351 ± 0.0043216 |

P7 cross-stage r lower in 20/20 pairs.


## Pilot 11-A paired results

| Model | Routing | Pearson r | Direction accuracy | Slope | RMS log2FC change | Prediction RMS change (%) |
| --- | --- | --- | --- | --- | --- | --- |
| P11A | Original | 0.51125860 | 0.76058632 | 0.04821497 | 0 | 0 |
| P11A | Same | 0.5113342 ± 0.0000970 | 0.7603013 ± 0.0005463 | 0.0481923 ± 0.0000164 | 0.0008006 ± 0.0000623 | 0.2153469 ± 0.0050468 |
| P11A | Cross | 0.5108873 ± 0.0000492 | 0.7621743 ± 0.0008133 | 0.0481713 ± 0.0000103 | 0.0031899 ± 0.0000564 | 0.2190031 ± 0.0036636 |
| P11A | Cross minus same | -0.0004469 ± 0.0000884 | 0.0018730 ± 0.0010925 | -0.0000209 ± 0.0000187 | 0.0023894 ± 0.0000795 | 0.0036562 ± 0.0071913 |

P11A cross-stage r lower in 20/20 pairs.


Only Top-4 indices were exchanged, using the same 20 deterministic pairings as Pilot 10. Each pairing exchanged 3,020 cells and left 66 unmatched slots unchanged. The spreads describe permutation variability only.

## Runtime

| Model | Training seconds | ms per step | Peak allocated GiB through training |
| --- | --- | --- | --- |
| P7 | 196.694 | 196.694 | 9.905 |
| P11-A | 202.732 | 202.732 | 9.905 |

Pilot 11-A developmental evaluation took 1150.0 s. The job completing the developmental panel (run-57070296) took 1199.9 s and reached 10.619 GiB peak allocation.

## Evaluation recovery and numerical checks

Training job 57066175 completed 1,000 updates and both fixed-panel scores before the developmental setup error. Evaluation-only job 57068069 stopped when a small-batch verification produced different Top-4 indices. In job 57070296 the first window's two strands had one different set among 12,288 cell-block comparisons between 64-cell and full-panel computations. Maximum routing score difference was 3.10e-6. The scoring path retained Pilot 10's full-panel queries. On the same full-panel queries, direct attention over 256 tokens agreed with the accelerated calculation within 6.34e-8 absolute pre-Softplus logit error for the first 64 slots on both strands in the original and first two swap conditions. Slurm elapsed times were 14m32s, 1m19s and 20m07s, totaling 35m58s on one GPU. No training was repeated.
