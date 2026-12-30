# Pilot 25 — Official mouse Axis-Contrast ACESO

run-57239315, NVIDIA L40S, PyTorch 2.6.0+cu124. Verified decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt, step 4000, 156 matching tensors, MD5 4d8d707380e201ef92e5336fe352a3ac. The model fingerprint was unchanged after inference.

Protocol SHA256 d69011cab142f688b4ffc22a7e7c0152b1b02c7c4e4374aadc76927d7972cd4e. The original 1,473 test windows matched the official archive. Earlier E1 runs scored published ACESO baselines on fold 3. SSA development manifests used training folds and fold 4 only. This evaluates held-out targets with existing cells. Sequence flanks can cross fold boundaries.

## Fixed evaluation

All nine layers, 524,288 bp, BF16 autocast, 64 sampled windows with 64 cells each. Relative L2 and prediction r use Axis-Contrast Fused Dense. Developmental scores cover 1,229 fold-3 peak–type records (1153 distinct peaks) in 608 windows using both orientations and test-panel normalization.

| Method | L2 % | Log r | Cell r | Spec r | Loss | Log2FC r | Direction % | OLS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Dense | 0.8488 | 0.15497217 | 0.15500610 | 0.06144495 | 0.0004240198 | 0.5483092 | 81.448 | 0.0938509 |
| Fused Dense | 0.0000 | 0.15501936 | 0.15505220 | 0.06145079 | 0.0004240139 | 0.5483202 | 81.367 | 0.0938489 |
| Local + Gist 12.5% | 5.2866 | 0.15498790 | 0.15499192 | 0.06109146 | 0.0004242303 | 0.5494293 | 81.286 | 0.0950301 |
| SSA 12.5% | 3.5528 | 0.15497726 | 0.15499233 | 0.06124456 | 0.0004240884 | 0.5475072 | 80.960 | 0.0940720 |

Five warmups and 64 synchronized CUDA measurements per method, with separate instrumented passes. Total attention includes the core, bias and pair updates. End-to-end includes the uncached backbone and readout.

| Method | Core ms | Bias ms | Pair ms | Total ms | E2E ms | SD ms | vs Original | vs Fused | Peak allocated/reserved GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Dense | 182.184 | 5.001 | 10.908 | 198.092 | 760.406 | 0.940 | 1.0000 | 0.7700 | 9.865 / 12.877 |
| Fused Dense | 9.883 | 1.300 | 10.945 | 22.129 | 585.549 | 0.717 | 1.2986 | 1.0000 | 9.865 / 13.627 |
| Local + Gist 12.5% | 1.914 | 1.297 | 11.004 | 14.215 | 578.402 | 0.307 | 1.3147 | 1.0124 | 9.865 / 13.627 |
| SSA 12.5% | 2.051 | 1.296 | 10.993 | 14.340 | 578.867 | 0.544 | 1.3136 | 1.0115 | 9.865 / 13.627 |

## Window bootstrap

Paired 95% percentile intervals, 2,000 replicates, seed 20. All methods use identical draws within each panel. Resampling keeps all positions and cells together in each of 64 ATAC windows, and all labeled peaks together in each of 608 developmental windows. Panel depth normalization is fixed. Contrasts are row method minus comparator. L2 and direction differences use percentage points. The standard table uses Pilot 23 float32 metrics. This section uses Pilot 20 float64 pooled moments for both point estimates and intervals. The two Log Pearson reductions were checked directly. Intervals are pointwise.

| Method | Comparator | L2_pct | prediction_r | log_r | per_cell_r |
| --- | --- | --- | --- | --- | --- |
| Original Dense | Absolute | 0.849 [0.825, 0.879] | 0.999963 [0.999960, 0.999965] | 0.154858 [0.134633, 0.170432] | 0.155006 [0.134730, 0.168995] |
| Fused Dense | Absolute | 0.000 [0.000, 0.000] | 1.000000 [1.000000, 1.000000] | 0.154905 [0.134648, 0.170486] | 0.155052 [0.134794, 0.169049] |
| Local + Gist 12.5% | Absolute | 5.287 [4.693, 6.153] | 0.998738 [0.998189, 0.999060] | 0.154849 [0.134550, 0.170395] | 0.154992 [0.134764, 0.169047] |
| SSA 12.5% | Absolute | 3.553 [3.318, 3.872] | 0.999361 [0.999245, 0.999453] | 0.154847 [0.134570, 0.170305] | 0.154992 [0.134854, 0.168955] |
| Fused Dense | Original Dense | -0.849 [-0.879, -0.825] | 0.000037 [0.000035, 0.000040] | 0.000047 [0.000002, 0.000086] | 0.000046 [0.000003, 0.000084] |
| Local + Gist 12.5% | Original Dense | 4.438 [3.858, 5.283] | -0.001225 [-0.001774, -0.000904] | -0.000010 [-0.000273, 0.000212] | -0.000014 [-0.000264, 0.000179] |
| Local + Gist 12.5% | Fused Dense | 5.287 [4.693, 6.153] | -0.001262 [-0.001811, -0.000940] | -0.000057 [-0.000316, 0.000161] | -0.000060 [-0.000298, 0.000129] |
| SSA 12.5% | Original Dense | 2.704 [2.477, 3.008] | -0.000601 [-0.000716, -0.000510] | -0.000012 [-0.000255, 0.000193] | -0.000014 [-0.000247, 0.000176] |
| SSA 12.5% | Fused Dense | 3.553 [3.318, 3.872] | -0.000639 [-0.000755, -0.000547] | -0.000059 [-0.000288, 0.000134] | -0.000060 [-0.000272, 0.000117] |
| SSA 12.5% | Local + Gist 12.5% | -1.734 [-2.381, -1.275] | 0.000624 [0.000354, 0.001104] | -0.000002 [-0.000223, 0.000234] | 0.000000 [-0.000203, 0.000229] |

| Method | Comparator | spec | loss | fc_r | direction | slope |
| --- | --- | --- | --- | --- | --- | --- |
| Original Dense | Absolute | 0.061445 [0.053127, 0.069224] | 0.000424 [0.0003365, 0.0005252] | 0.548309 [0.517454, 0.581531] | 81.448 [79.392, 83.556] | 0.093851 [0.085409, 0.103841] |
| Fused Dense | Absolute | 0.061451 [0.053141, 0.069236] | 0.000424 [0.0003365, 0.0005252] | 0.548320 [0.517478, 0.581540] | 81.367 [79.293, 83.478] | 0.093849 [0.085408, 0.103844] |
| Local + Gist 12.5% | Absolute | 0.061091 [0.052562, 0.069094] | 0.0004242 [0.0003368, 0.0005254] | 0.549429 [0.518416, 0.582038] | 81.286 [79.179, 83.413] | 0.095030 [0.086360, 0.104864] |
| SSA 12.5% | Absolute | 0.061245 [0.052778, 0.069228] | 0.0004241 [0.0003366, 0.0005253] | 0.547507 [0.516843, 0.580551] | 80.960 [78.897, 83.055] | 0.094072 [0.085590, 0.104059] |
| Fused Dense | Original Dense | 0.000006 [-0.000029, 0.000042] | -5.951e-09 [-1.299e-08, 1.289e-09] | 0.000011 [-0.000040, 0.000064] | -0.081 [-0.252, 0.000] | -0.000002 [-0.000013, 0.000009] |
| Local + Gist 12.5% | Original Dense | -0.000353 [-0.001120, 0.000393] | 2.104e-07 [6.618e-08, 3.986e-07] | 0.001120 [-0.001941, 0.004104] | -0.163 [-0.894, 0.581] | 0.001179 [0.000531, 0.001842] |
| Local + Gist 12.5% | Fused Dense | -0.000359 [-0.001124, 0.000390] | 2.164e-07 [7.273e-08, 4.021e-07] | 0.001109 [-0.001922, 0.004088] | -0.081 [-0.796, 0.658] | 0.001181 [0.000531, 0.001846] |
| SSA 12.5% | Original Dense | -0.000200 [-0.000752, 0.000353] | 6.86e-08 [8.88e-09, 1.322e-07] | -0.000802 [-0.002895, 0.001290] | -0.488 [-1.207, 0.240] | 0.000221 [-0.000256, 0.000715] |
| SSA 12.5% | Fused Dense | -0.000206 [-0.000753, 0.000358] | 7.455e-08 [1.528e-08, 1.388e-07] | -0.000813 [-0.002907, 0.001279] | -0.407 [-1.114, 0.250] | 0.000223 [-0.000247, 0.000718] |
| SSA 12.5% | Local + Gist 12.5% | 0.000153 [-0.000422, 0.000710] | -1.418e-07 [-3.093e-07, -7.584e-10] | -0.001922 [-0.004159, 0.000305] | -0.325 [-1.053, 0.330] | -0.000958 [-0.001461, -0.000444] |
