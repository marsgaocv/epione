# Pilot 6 cell-conditioning audit

Source job 56634250. Evaluation replay job 56635420. All 64 validation windows and 64 fixed slots per window. The window manifest, cell indices and frozen model fingerprint were checked against the source. Each window used the original deterministic permutation in SSA alone. Frozen readout weights, DNA, targets and cell order at the readout were unchanged.

## Recorded AdamW statistics

Each entry lists steps 250 / 500 / 1000. All quantities except the ratio are tensor RMS. Gradients are accumulated and clipped as in training. Root refers to the elementwise bias-corrected square root of the second moment. Update compares parameters immediately before and after the recorded step, including weight decay. Displacement compares against initialization. Epsilon is 1e-12 for both gamma tensors and 1e-8 elsewhere.

At step 0, only the gate has a nonzero first gradient (1.64283e-7). All updates and displacements are zero. Moments and ratios are unavailable before the first update.

|Tensor|Gradient|Root|Root / ε|Update|Displacement|
|---|---|---|---|---|---|
|alpha|4.97e-07 / 2.61e-06 / 2.12e-06|1.38e-06 / 1.61e-06 / 1.71e-06|138 / 161 / 171|8.12e-05 / 3.49e-05 / 1.31e-06|0.0223 / 0.0305 / 0.0331|
|pool.weight|5.78e-11 / 2.84e-10 / 3.32e-10|1.02e-10 / 1.76e-10 / 2.3e-10|0.0102 / 0.0176 / 0.023|1.02e-06 / 6.73e-07 / 2.45e-07|9.42e-05 / 0.000222 / 0.000241|
|local.weight|3.31e-11 / 1.72e-10 / 5.15e-11|2.52e-11 / 7.08e-11 / 1.22e-10|0.00252 / 0.00708 / 0.0122|2.04e-07 / 2.11e-07 / 4.93e-07|1.49e-05 / 4.46e-05 / 0.000114|
|cell.weight|2.3e-11 / 1.22e-10 / 5.61e-11|2.13e-11 / 5.36e-11 / 8.35e-11|0.00213 / 0.00536 / 0.00835|1.51e-07 / 1.62e-07 / 3.08e-07|1.38e-05 / 3.45e-05 / 4.77e-05|
|key.weight|3.61e-11 / 2.04e-10 / 7.38e-11|3.17e-11 / 8.49e-11 / 1.34e-10|0.00317 / 0.00849 / 0.0134|2.54e-07 / 2.31e-07 / 4.07e-07|1.99e-05 / 5.58e-05 / 0.000112|
|value.weight|9.42e-10 / 2.44e-09 / 2.38e-09|9.71e-10 / 1.67e-09 / 2.07e-09|0.0971 / 0.167 / 0.207|3.72e-06 / 2.62e-06 / 4.8e-06|0.000562 / 0.000893 / 0.00101|
|out.weight|3.72e-10 / 1.33e-09 / 1.38e-09|3.12e-10 / 7.9e-10 / 1.13e-09|0.0312 / 0.079 / 0.113|1.82e-06 / 2.18e-06 / 4.57e-06|0.000167 / 0.000384 / 0.000477|
|gamma.weight|6.6e-13 / 3.13e-12 / 1.66e-12|5.66e-13 / 1.56e-12 / 2.5e-12|0.566 / 1.56 / 2.5|1.94e-05 / 1.38e-05 / 1.97e-05|0.00187 / 0.00415 / 0.00734|
|gamma.bias|1.67e-11 / 9.42e-11 / 3.03e-11|1.38e-11 / 3.72e-11 / 6.2e-11|13.8 / 37.2 / 62|6.13e-05 / 2.52e-05 / 3.43e-05|0.00838 / 0.0143 / 0.0205|

## Paired sensitivity

Each entry gives **absolute RMS difference / relative RMS difference (%) / cosine**. Relative difference divides by original RMS. Cosine uses the flattened paired tensors over all windows. A dash means the original norm is zero. Routing uses head-averaged logits and binary 96-chunk masks. Gist attention uses corresponding chunk IDs. Token attention uses all 6,144 genomic positions per head, with zero outside each selected set. Retrieved features sum the gist and detail paths. Delta is the readout of the gated update alone, before adding the frozen logits. Repeating each block across 64 bins leaves its RMS unchanged.

|Stage|0|250|500|1000|
|---|---|---|---|---|
|query|0.5328 / 72.99 / 0.7336220761|0.5327 / 72.77 / 0.7352263427|0.5319 / 71.81 / 0.7421428939|0.5317 / 70.97 / 0.7481358499|
|route|0.1793 / 67.02 / 0.7754350777|0.1886 / 46.32 / 0.8927172511|0.2083 / 36.09 / 0.9348707322|0.2489 / 41.96 / 0.9119600364|
|top4|0.2106 / 103.2 / 0.4679660797|0.1711 / 83.84 / 0.6485017141|0.1318 / 64.59 / 0.7914148966|0.1323 / 64.82 / 0.7899233500|
|gist_attention|0.001043 / 9.829 / 0.9951698296|0.001172 / 11 / 0.9939542654|0.001296 / 12.07 / 0.9927106537|0.00139 / 12.89 / 0.9916912095|
|token_attention|0.000841 / 103.2 / 0.4675267674|0.0006828 / 83.45 / 0.6518340139|0.00052 / 63.45 / 0.7986954945|0.0005228 / 63.53 / 0.7981664483|
|gist|0.0168 / 2.276 / 0.9997410822|0.02316 / 1.627 / 0.9998676040|0.0303 / 1.534 / 0.9998823498|0.03545 / 1.649 / 0.9998641109|
|detail|0.2492 / 28.91 / 0.9582131873|0.204 / 11.82 / 0.9930158713|0.1178 / 4.813 / 0.9988418807|0.1415 / 5.325 / 0.9985823971|
|retrieved|0.2522 / 15.95 / 0.9872831717|0.2088 / 6.669 / 0.9977762846|0.1283 / 2.915 / 0.9995751092|0.1555 / 3.248 / 0.9994726294|
|projected|0.1456 / 16.02 / 0.9871719416|0.1212 / 6.623 / 0.9978069153|0.07478 / 2.908 / 0.9995773107|0.09035 / 3.232 / 0.9994777547|
|gated|0 / — / —|0.002702 / 6.623 / 0.9978069153|0.002282 / 2.908 / 0.9995773107|0.002991 / 3.232 / 0.9994777547|
|delta|0 / — / —|0.002805 / 3.557 / 0.9993671477|0.002279 / 1.861 / 0.9998278294|0.004964 / 3.514 / 0.9993886661|
|logits|0 / 0 / 1.0000000000|0.002805 / 0.02446 / 0.9999999703|0.002279 / 0.0199 / 0.9999999802|0.004964 / 0.04338 / 0.9999999059|
|predictions|0 / 0 / 1.0000000000|8.064e-07 / 0.3167 / 0.9999950024|1.076e-06 / 0.4216 / 0.9999911646|2.274e-06 / 0.8869 / 0.9999615343|

## Routing and prediction changes

Jaccard and exact match compare original and permuted sets for the same cell slot and query block. Metric changes are shuffled minus original. Replay error is the largest absolute difference across both sets of metrics versus the saved Pilot 6 diagnostic.

|Step|Gate|Jaccard|Identical sets|Δ Log Pearson|Δ Per-cell Pearson|Δ Specificity r|Δ Loss|Replay error|
|---|---|---|---|---|---|---|---|---|
|0|0|0.369552|0.11307|0|0|0|0|0|
|250|0.0222887|0.553203|0.276548|-1.2815e-05|-1.32173e-05|-1.01328e-06|-2.03727e-10|0|
|500|0.0305183|0.714003|0.468595|8.13603e-06|-2.42889e-06|2.90573e-07|-5.52973e-10|0|
|1000|0.0331062|0.714267|0.475365|-2.61813e-05|-3.59565e-05|-2.77869e-05|4.19095e-09|0|

## Interpretation

- At every trained checkpoint the tensor RMS of the AdamW root is below 0.023 times epsilon for pooling, both queries and keys. Value and output also remain below epsilon. These tensors moved, but the denominator is consistent with substantial damping. Gamma weights cross 1 between steps 250 and 500. Tensor aggregates cannot resolve individual coordinates or establish what a different epsilon would have achieved.
- At step 1000, 52.46% of Top-4 sets change. Token attention changes by 63.53% relative RMS and its weighted values by 5.325%. Gist attention changes by 12.89% and its weighted values by 1.649%. Their sum changes by 3.248%. Shared structure among selected values could explain this drop, but the audit does not isolate its cause.
- Projection preserves most relative sensitivity. The scalar gate scales absolute differences by 0.0331062 and preserves relative differences. The frozen logits reduce relative change from 3.514% of the readout correction to 0.04338% of total logits with identical absolute difference. Softplus predictions differ by 0.8869% relative RMS. Single-permutation metric changes are small and vary in sign across checkpoints.
