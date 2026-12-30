# Pilot 19 — Training-free attention ablations

run-57157731, NVIDIA L40S, 1.201 GPU-hours through verification. Frozen ACESO step 14,500, BF16 autocast, 524,288 bp, batch one. All nine layers use the indicated method. Each sparse query uses 512 of 4,096 full-resolution tokens.

Five warmups and 64 synchronized CUDA measurements per method. End-to-end latency covers GPU input through final predictions. Separate instrumented passes measure attention after rotary encoding through aggregation, including pooling, routing and gathering when performed. Inclusive time adds bias construction and pair updates. Disabled retains both and returns zero in place of MHA.

| Method | E2E ms | SD | Windows/s | vs Fused | Core ms | Bias ms | Pair ms | Inclusive ms | Allocated/reserved GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fused | 582.79 | 0.82 | 1.716 | 1.0000 | 9.890 | 1.372 | 11.042 | 22.304 | 9.865 / 13.607 |
| SSA | 577.50 | 0.38 | 1.732 | 1.0092 | 2.064 | 1.372 | 11.043 | 14.480 | 9.882 / 13.627 |
| NoGist | 577.62 | 0.37 | 1.731 | 1.0090 | 1.563 | 1.373 | 11.014 | 13.951 | 9.883 / 13.627 |
| Random | 578.50 | 0.38 | 1.729 | 1.0074 | 1.905 | 1.375 | 11.047 | 14.327 | 9.865 / 13.609 |
| Local | 578.34 | 0.37 | 1.729 | 1.0077 | 1.658 | 1.373 | 11.007 | 14.038 | 9.865 / 13.607 |
| Disabled | 567.59 | 0.34 | 1.762 | 1.0268 | 0.130 | 1.389 | 10.961 | 12.480 | 9.865 / 13.602 |

NoGist replays only SSA indices for the same strand, window and layer. With the source SSA pass included, both passes sum to 1155.12 ms per window. The timing panel holds up to 18 MiB of indices during SSA and replay. Random draws eight distinct chunks per head and query block using a generator seeded by sample index. Local uses a 512-token sliding window with ties resolved left and windows shifted inward at edges.

Standard validation uses 64 fixed windows and 64 cells. Pilot 10 developmental evaluation uses 610 fold-4 windows, both orientations and 1,228 peaks. Fused developmental totals come from job 57150432.

| Method | Log r | Per-cell r | Spec r | Loss | Log2FC r | Direction | OLS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fused | 0.15879655 | 0.15851791 | 0.05898591 | 0.0003508050 | 0.5115991 | 75.73% | 0.0480789 |
| SSA | 0.15882856 | 0.15853664 | 0.05904286 | 0.0003508153 | 0.5113279 | 75.33% | 0.0483127 |
| NoGist | 0.15842912 | 0.15807407 | 0.05955590 | 0.0003510555 | 0.5129516 | 75.65% | 0.0501809 |
| Random | 0.15279564 | 0.15286979 | 0.05191563 | 0.0003539866 | 0.4727237 | 73.53% | 0.0353448 |
| Local | 0.15786815 | 0.15751991 | 0.05893131 | 0.0003512157 | 0.5121454 | 75.65% | 0.0507818 |
| Disabled | 0.13990641 | 0.13972226 | 0.04461412 | 0.0003976405 | 0.4788541 | 74.35% | 0.0240839 |

Relative L2 error (%) against Fused Dense after complete Transformer blocks and Softplus, pooled across standard windows.

| Method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fused | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SSA | 2.0000 | 3.0262 | 4.4575 | 5.6072 | 5.7830 | 7.0252 | 7.3193 | 7.8142 | 9.0389 | 3.8776 |
| NoGist | 4.3051 | 6.9177 | 8.2541 | 10.5460 | 11.0715 | 12.5326 | 13.7568 | 14.2528 | 16.0832 | 8.3138 |
| Random | 8.4222 | 11.1811 | 14.6631 | 17.2863 | 19.4128 | 24.3186 | 26.9508 | 27.9095 | 30.3612 | 41.7072 |
| Local | 4.7075 | 8.0854 | 10.1529 | 12.8884 | 13.4316 | 15.3554 | 16.9681 | 18.4236 | 20.4649 | 12.4747 |
| Disabled | 26.7745 | 37.7336 | 46.9985 | 51.6625 | 54.7100 | 61.3449 | 65.7931 | 70.9891 | 79.0593 | 245.3626 |

The preflight verified zero attention output and unchanged FFN inputs for Disabled, and bitwise equality with the Pilot 18 SSA kernel on the first window in all nine layers.

SSA maximum sampled relative L2 against explicit attention 1.94e-05.

NoGist maximum sampled relative L2 against explicit attention 0.000128.

Random maximum sampled relative L2 against explicit attention 5.06e-05.

Local maximum sampled relative L2 against explicit attention 9.23e-05.

Fused maximum change from Pilot 18 across standard metrics 0, across log2FC values 0.

SSA maximum change from Pilot 18 across standard metrics 0, across log2FC values 0.
