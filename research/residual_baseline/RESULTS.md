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
