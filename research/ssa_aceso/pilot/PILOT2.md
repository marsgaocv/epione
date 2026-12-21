# SSA Pilot 2 — epoch-wise cell sampling

Pilot 1 used fixed training cells (56568719, c1cc0e3). Pilot 2 (56574081, 10f6ec4) used 64 uniform draws with replacement from 43,123 cells per window via NumPy default_rng((0, epoch, window_index)). The job used PILOT2=1 with the same frozen_pilot.sbatch script on one L40S. Pilot 2 retained sparse binned targets and recomputed the frozen readout with the selected RNA states on cached DNA. The fixed checkpoint evaluation panels were identical, including the training panel.

All 8,000 draws replayed exactly. All 7,744 repeat visits changed their sample across 31 full epochs and 64 windows of the last epoch. Both jobs had identical initial SSA tensors, frozen model digests, window and evaluation cell manifests and step-zero metrics. Pilot 2 verified validation embeddings at every checkpoint and the readout digest after training.

Pilot 2 had slightly higher final correlations. Its validation loss was higher by 5.24 × 10⁻¹⁰. Both runs converged to nearly identical top-four sets across cells. This comparison uses one seed.

| Step | Pilot | Log Pearson | Per-cell Pearson | Specificity | Validation loss | Fixed training loss | Gate | Routing Jaccard |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.15875952 | 0.15847985 | 0.05898072 | 0.000350810355 | 0.000308543385 | 0.0000000 | 0.9412198 |
| 0 | 2 | 0.15875952 | 0.15847985 | 0.05898072 | 0.000350810355 | 0.000308543385 | 0.0000000 | 0.9412198 |
| 100 | 1 | 0.15877783 | 0.15849443 | 0.05903559 | 0.000350804708 | 0.000308540009 | 0.0062817 | 0.9399471 |
| 100 | 2 | 0.15878487 | 0.15850025 | 0.05905207 | 0.000350802322 | 0.000308538816 | 0.0073289 | 0.9407644 |
| 250 | 1 | 0.15899451 | 0.15862101 | 0.06015225 | 0.000350757677 | 0.000308500486 | 0.0230608 | 0.9439629 |
| 250 | 2 | 0.15906289 | 0.15868840 | 0.06010798 | 0.000350751216 | 0.000308505725 | 0.0222001 | 0.9280205 |
| 500 | 1 | 0.15893757 | 0.15850896 | 0.06095026 | 0.000350724498 | 0.000308472256 | 0.0341412 | 0.9857118 |
| 500 | 2 | 0.15912825 | 0.15867653 | 0.06102655 | 0.000350723480 | 0.000308477494 | 0.0305935 | 0.9861382 |
| 1000 | 1 | 0.15892005 | 0.15849882 | 0.06083541 | 0.000350721064 | 0.000308469811 | 0.0353231 | 0.9976133 |
| 1000 | 2 | 0.15903147 | 0.15857805 | 0.06097412 | 0.000350721588 | 0.000308472489 | 0.0327610 | 0.9927852 |

![Checkpoint loss and training batch loss](pilot-loss-curves.png)

The third panel shows individual eight-window updates sampled every 25 steps. The per-cell metric follows the original column-wise scorer, so a column can represent different cells across windows.

| Resource | Pilot 1 | Pilot 2 |
|---|---:|---:|
| Slurm elapsed | 10m 12s | 9m 58s |
| GPU-hours | 0.1700 | 0.1661 |
| Mean optimizer step | 0.1901 s | 0.1972 s |
| Cached training peak | 1.298 GiB | 1.305 GiB |
| Overall peak | 9.905 GiB | 9.905 GiB |

