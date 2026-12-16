# R0 results

## Smoke run: 3 windows (S1: t057, t068, t084), tier b (GSE280587), 151 regions
Jobs 55980454 (type_mean source, 27,013 GSE205117 training cells, 1 min 44 s) and 55980458 (eval, 1 min 15 s).
Output: `$SCRATCH/epione_work/runs/residual_baseline/smoke_3win/{metrics,paired}.tsv`. Bootstrap n = 200.

Pooled stratum. Common evaluable cells = 3,328 (F ≥ 50 within these 3 windows).

| row | SC1 AUROC | SC2 AUPRC | SC3 within r | PB1 [95% CI] | PB2 [95% CI] |
|---|---|---|---|---|---|
| aceso | 0.814 | 0.510 | 0.029 | 0.779 [0.739, 0.810] | 0.345 [0.298, 0.390] |
| type_mean | 0.832 | 0.531 | – | 0.812 [0.781, 0.838] | 0.415 [0.378, 0.458] |
| comb_log | 0.832 | 0.529 | 0.029 | 0.813 [0.782, 0.838] | 0.414 [0.376, 0.455] |
| comb_add | 0.831 | 0.531 | 0.029 | 0.820 [0.788, 0.845] | 0.421 [0.381, 0.459] |

Paired per-cell differences (median, 95% bootstrap CI):
- comb_log − type_mean: SC1 0.000 [−0.0003, 0.0002], SC2 0.000.
- comb_add − type_mean: SC1 −0.0005 [−0.0009, −0.0002], SC2 −0.0002 (n.s.).

The within (E7.75–E8.5) and beyond (E9.0) strata show the same pattern.

**Sanity check.** The aceso and type_mean values are close to the paper's full tier-b values (PB1 0.787 / 0.813),
and the gap between them points the same way.

**Reading.** Post hoc, ACESO's within-type deviation adds essentially nothing on top of type_mean.
- comb_log equals type_mean.
- comb_add is higher by 0.006–0.008 on PB1/PB2, well inside the CIs.
- ACESO's within-type signal is small (SC3 r ≈ 0.03).

**Limits.**
- 3 windows only.
- ACESO was trained to predict the full profile, not the residual, so this does not test a residual-trained model.

## R1 quick run: residual-trained decoder, 500 steps (job 55984924, L40S, 3 h 14 min)
Validation is the original fold 3: the same 32 windows × 64 cells as E1, so the rows below are paired.
Init: ACESO stage-A best. Speed 22.8 s/step. GPU utilisation 98–100% (GPU-bound; data loading is not the limit).

| model | val_pearson_log | per_cell | spec_r |
|---|---|---|---|
| ACESO stage-A best (E1, job 55770299) | 0.1561 | 0.1539 | 0.0568 |
| leave-one-out type baseline alone (R1 step 0) | 0.1568 | 0.1553 | 0.0598 |
| R1 step 125 | 0.1637 | 0.1615 | 0.0687 |
| R1 step 250 | 0.1639 | 0.1618 | 0.0691 |
| R1 step 375 | 0.1642 | 0.1619 | 0.0682 |
| R1 step 500 | **0.1645** | 0.1621 | 0.0682 |

**Reading.**
- The trained residual beats both the baseline and ACESO on the same windows: val r +0.008, spec_r +0.009 to +0.011.
- Most of the gain arrives by step 125. Afterwards val r rises slowly.

**Caveats.**
- No confidence interval: one sample of 32 windows.
- val_pearson_log is not depth-normalised, so part of the gain may be per-cell depth, which the baseline lacks.
  The depth-normalised Fig 3 metrics (SC/PB on tier b) are needed to tell shape gains from depth gains.
- On these windows the type baseline alone already equals ACESO.

## R1 on the paper's tier b: 143 windows, 4,476 peaks, 9,000 GSE280587 cells (jobs 56024230 / 56024243)
**Harness check.** Our predictions for the published checkpoint match the 3 archived windows: r = 1.00000, median
relative difference 0.15% (bf16). Our `aceso` and `type_mean` rows reproduce the paper's values: PB1 0.787 / 0.813,
PB2 0.394 / 0.464, SC1 0.832 / 0.847.

Pooled stratum, 95% bootstrap CIs over peaks (PB) or cells (SC). These metrics are depth-normalised.

| row | SC1 AUROC | SC2 AUPRC | SC3 within r | PB1 | PB2 |
|---|---|---|---|---|---|
| aceso (paper row, axesw s4000) | 0.832 | 0.347 | 0.015 | 0.787 [0.780, 0.795] | 0.394 [0.388, 0.400] |
| acesoA (stage-A best; R1 init) | 0.831 | 0.348 | 0.016 | 0.784 | 0.372 |
| type_mean | 0.847 | 0.365 | – | 0.813 [0.807, 0.820] | 0.464 [0.457, 0.471] |
| comb_add (post hoc) | 0.845 | 0.364 | 0.015 | 0.817 | 0.470 |
| **r1 (residual-trained, 500 steps)** | **0.847** | **0.365** | 0.012 | **0.824 [0.819, 0.831]** | **0.482 [0.474, 0.489]** |

Paired per-cell differences:
- r1 − type_mean: SC1 +0.0003, SC2 +0.0003 (CIs exclude 0; tiny).
- r1 − aceso: SC1 +0.014, SC2 +0.015.

The beyond stratum (E9.0, a stage absent from the reference) shows the same: r1 PB1 0.834 vs type_mean 0.827, PB2 0.490 vs 0.476.

**Reading.**
- R1 is the first row to beat type_mean on the paper's own benchmark.
  - The gain is at the cell-type pseudobulk level: PB1 +0.011, PB2 +0.018, with essentially non-overlapping CIs on PB2.
  - It holds for a stage outside the reference.
- R1 beats the published ACESO by a wide margin: PB2 +0.088.
- At the single-cell level R1 is only marginally above type_mean.
- Within-type variation is not learnt: SC3 ≈ 0.01, the same or lower than ACESO.
- So R1 refines the cell-type profiles (sequence- and state-aware correction of the reference mean). It does not
  resolve cells within a type.

## R1 long run (job 56024260, in progress)
val_pearson_log at steps 250 / 500 / 750 / 1000: 0.1641 / 0.1637 / 0.1646 / 0.1639. It plateaued by step 250,
so longer training adds nothing on this metric.

## AlphaGenome vs Borzoi under the same R1 recipe (jobs 56039064 / 56039066 / 56039070)
The Borzoi trunk is initialised from stage2_ft160k_mixed/last.pt (step 40,000, BN statistics saved, val 0.164).
The embedding, fold split, steps and residual form are the same as the AlphaGenome run.
Flashzoi was not used because the env has no flash_attn and its checkpoints lack BN statistics.

| row | trunk | residual | PB1 | PB2 | SC1 | SC2 | SC3 |
|---|---|---|---|---|---|---|---|
| aceso (paper row) | AlphaGenome | no | 0.787 | 0.394 | 0.832 | 0.347 | 0.015 |
| bz (stage2 last) | Borzoi | no | 0.784 | 0.397 | 0.831 | 0.350 | 0.017 |
| type_mean | – | – | 0.813 | 0.464 | 0.847 | 0.365 | – |
| r1 | AlphaGenome | yes | 0.824 [0.819, 0.831] | 0.482 [0.474, 0.489] | 0.847 | 0.365 | 0.012 |
| r1_borzoi | Borzoi | yes | 0.824 [0.819, 0.831] | 0.483 [0.475, 0.490] | 0.847 | 0.364 | 0.014 |

Pooled stratum. The beyond stratum gives the same: r1 0.834 / 0.490 vs r1_borzoi 0.835 / 0.491 on PB1 / PB2.
On original fold 3, val_pearson_log is 0.1645 (AlphaGenome) vs 0.1648 (Borzoi).
Speed: AlphaGenome 22.8 s/step, Borzoi 1.1 s/step (10 min for 500 steps).

**Reading.**
- AlphaGenome and Borzoi are indistinguishable, both without and with the residual form.
- The gain over ACESO and Scooby comes entirely from the residual framing (type baseline + learned correction), not
  from the AlphaGenome trunk.
- At equal accuracy Borzoi is about 20× cheaper per step. Further R1 experiments can run on Borzoi.
