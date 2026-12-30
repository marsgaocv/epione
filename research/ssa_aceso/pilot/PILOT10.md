# Pilot 10 fold-4 developmental accessibility audit

Evaluation run-56756065. The two ACESO checkpoints are the original 14,500-step decoder and the 4,000-step axis-contrast decoder. Pilot checkpoints use step 1,000 and the original decoder. The protocol follows 15_eval_within_type.py with depth normalization restricted to the 610 fold-4 windows containing the 1,228 selected peak-type pairs. Archived baseline values use the paper’s wider normalization panel.


## Fold-4 coverage

| Type | Peak-type pairs | In 64 validation windows |
| --- | --- | --- |
| Cardiomyocytes | 99 | 3 |
| Endothelium | 67 | 9 |
| Erythroid1 | 62 | 3 |
| Gut | 200 | 7 |
| Paraxial_mesoderm | 200 | 4 |
| Pharyngeal_mesoderm | 200 | 9 |
| Spinal_cord | 200 | 12 |
| Surface_ectoderm | 200 | 2 |
| Total | 1228 | 49 |
| Unique peak IDs | 1154 | 47 |

## Pooled developmental log2FC

| Decoder | Pearson r | Sign fraction | OLS slope |
| --- | --- | --- | --- |
| StageA | 0.5115206 | 0.7573290 | 0.0480697 |
| Contrast | 0.5665456 | 0.7988599 | 0.1038664 |
| P7 | 0.5116520 | 0.7540717 | 0.0481686 |
| P8 | 0.5107716 | 0.7557003 | 0.0481799 |
| MLP | 0.5111084 | 0.7548860 | 0.0481651 |
| Dense | 0.5118942 | 0.7565147 | 0.0483481 |
| ArchiveA | 0.5115639 | 0.7557003 | 0.0480950 |
| ArchiveC | 0.5668241 | 0.8013029 | 0.1038370 |

## Replay against archived fold-4 log2FC

| Decoder | Correlation | RMS difference | Max difference after type centering |
| --- | --- | --- | --- |
| StageA | 0.9999629 | 0.0015507 | 0.0019021 |
| Contrast | 0.9999165 | 0.0052818 | 0.0033581 |

## Pearson r by type

| Type | StageA | Contrast | P7 | P8 | MLP | Dense |
| --- | --- | --- | --- | --- | --- | --- |
| Cardiomyocytes | 0.3155198 | 0.5162604 | 0.3197112 | 0.3224301 | 0.3181356 | 0.3219428 |
| Endothelium | 0.4704223 | 0.6111236 | 0.4773427 | 0.4754227 | 0.4712202 | 0.4783482 |
| Erythroid1 | 0.3664688 | 0.6168549 | 0.3650816 | 0.3636675 | 0.3636872 | 0.3660100 |
| Gut | 0.4985379 | 0.5749475 | 0.4993716 | 0.4978985 | 0.4994692 | 0.4988973 |
| Paraxial_mesoderm | 0.6034265 | 0.6988875 | 0.6060960 | 0.6058265 | 0.6068944 | 0.6056997 |
| Pharyngeal_mesoderm | 0.5838698 | 0.6386229 | 0.5825298 | 0.5827520 | 0.5836720 | 0.5847550 |
| Spinal_cord | 0.6899316 | 0.7113351 | 0.6885104 | 0.6873358 | 0.6883533 | 0.6885544 |
| Surface_ectoderm | 0.3831589 | 0.4823436 | 0.3825168 | 0.3812315 | 0.3810030 | 0.3828374 |

## P7 routing swaps

| Condition | Pearson r | Sign fraction | OLS slope | RMS log2FC change | Relative prediction RMS % |
| --- | --- | --- | --- | --- | --- |
| Original | 0.5116520 | 0.7540717 | 0.0481686 | 0 | 0 |
| same | 0.5116414 ± 0.0000353 | 0.7541938 ± 0.0003985 | 0.0481767 ± 0.0000023 | 0.0004513 ± 0.0000484 | 0.2456768 ± 0.0035720 |
| cross | 0.5112162 ± 0.0000352 | 0.7569625 ± 0.0004156 | 0.0480981 ± 0.0000033 | 0.0034361 ± 0.0000375 | 0.2556119 ± 0.0034569 |
| Cross minus same | -0.0004251 ± 0.0000552 | 0.0027687 ± 0.0005542 | -0.0000785 ± 0.0000046 | 0.0029848 ± 0.0000579 | 0.0099351 ± 0.0043216 |

Mean ± sample SD across 20 paired permutations. Relative prediction RMS uses strand-averaged masked bin predictions across all evaluated windows and cells, before group normalization. RMS log2FC change uses the 1,228 peak-type pairs. Each pair uses the same balanced cell subsets. Unpaired cells keep their own routes. These are permutation spreads for one model and panel.

## Individual paired results

| Pair | Same r | Cross r | Cross minus same | Same RMS log2FC change | Cross RMS log2FC change |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.5116377 | 0.5112567 | -0.0003810 | 0.0003613 | 0.0033422 |
| 1 | 0.5116187 | 0.5111507 | -0.0004681 | 0.0005193 | 0.0034003 |
| 2 | 0.5116258 | 0.5112599 | -0.0003659 | 0.0004986 | 0.0034296 |
| 3 | 0.5116570 | 0.5112036 | -0.0004534 | 0.0003743 | 0.0034388 |
| 4 | 0.5116085 | 0.5111768 | -0.0004316 | 0.0004415 | 0.0034393 |
| 5 | 0.5116672 | 0.5111900 | -0.0004773 | 0.0004549 | 0.0034102 |
| 6 | 0.5116378 | 0.5111796 | -0.0004582 | 0.0005396 | 0.0034655 |
| 7 | 0.5116349 | 0.5111873 | -0.0004476 | 0.0004269 | 0.0034451 |
| 8 | 0.5116108 | 0.5112255 | -0.0003853 | 0.0004442 | 0.0034135 |
| 9 | 0.5116673 | 0.5111969 | -0.0004704 | 0.0004137 | 0.0034416 |
| 10 | 0.5116312 | 0.5112704 | -0.0003608 | 0.0005098 | 0.0034713 |
| 11 | 0.5116901 | 0.5111775 | -0.0005126 | 0.0004478 | 0.0034951 |
| 12 | 0.5115636 | 0.5112262 | -0.0003373 | 0.0004774 | 0.0034260 |
| 13 | 0.5116914 | 0.5112166 | -0.0004748 | 0.0003784 | 0.0035147 |
| 14 | 0.5115988 | 0.5112772 | -0.0003216 | 0.0004929 | 0.0034357 |
| 15 | 0.5116490 | 0.5112042 | -0.0004448 | 0.0004711 | 0.0034476 |
| 16 | 0.5116771 | 0.5112553 | -0.0004218 | 0.0004700 | 0.0034046 |
| 17 | 0.5116089 | 0.5112403 | -0.0003686 | 0.0004589 | 0.0034367 |
| 18 | 0.5116463 | 0.5112247 | -0.0004216 | 0.0004286 | 0.0034656 |
| 19 | 0.5117050 | 0.5112053 | -0.0004997 | 0.0004179 | 0.0033988 |

## Protocol and checks

The archived GSE205117 merfish_frag evaluator samples up to 200 reproducible differential peaks per cell type per split with random state 0, and up to 200 cells per stage and type using seed 0. The eight types use edgeR quasi-likelihood FDR below 0.05 and absolute log2FC at least log2(1.5). The selected fold-4 records were recovered from within_type_eval_axesw_s4000.tsv and matched the first ten columns of within_type_eval_ag_stageA_s1000.tsv. The unsampled within_type_valset.tsv.gz was absent from the extracted directory. The 64 pilot windows include 28 containing at least one selected record.

The replay uses forward and reverse complement predictions averaged after Softplus, valid-sequence masking, whole 32 bp bins overlapping each peak, stage and cell-type mean sums divided by total predicted accessibility, then log2 E8.75 over E8.0. Depth denominators were restricted to the 610 fold-4 windows. Residual discrepancies after centering by type prevent an exact replication claim. During inspection, a mixed-split archive preview exposed a fold-3 result row and summary. No fold-3 examples or scores were used in evaluation.

The step-14,500 and step-4,000 files each contain 156 matching model tensors. The stage A file is decoder_ag_scooby_ft160k_mixed.best.pt and the axis-contrast file is decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt. Its MD5 matches the training documentation. These are validation results used in model selection.

P7 repeats a single correction per cell across 64 bins in a 2,048 bp block. Maximum within-block pre-Softplus correction range across the 610 windows and both strands was zero. P8 expands the same normalized query to the cell axis and repeats routing, attention and projection. Its first-window update difference across 64 slots was zero on both strands. The frozen readout remains cell-specific.

Of 3,086 sampled cells, 3,020 per permutation were exchanged within type using disjoint pairs. The same 66 unmatched slots per paired comparison retained original indices. Permutations used seeds (0, i), i from 0 to 19, fixed across genomic positions and strands. Only the Top-4 indices moved. Recipient queries, gist paths, readouts and labels stayed fixed. Conditional chunk attention was recombined using log partition weights. On the first window and both strands, original and first same-stage and cross-stage results agreed with direct 256-token attention to within 5.22e-8 absolute pre-Softplus logit error.
