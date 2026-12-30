# Pilot 18 — End-to-end attention replacement

run-57150432, NVIDIA L40S, 1.486 GPU-hours. Frozen ACESO step 14,500, unchanged fingerprint, BF16 autocast, batch one. Each pass recomputes the backbone from 524,288 bp. All nine blocks use the same method. SSA density counts retained raw tokens, with a mean gist for each omitted chunk.

Five warmups plus a hook check per method. CUDA event means across 64 fixed windows with 64 cells, from GPU input through predictions. Separate instrumented passes measure the core from post-RoPE to pre-output projection including SSA overhead. Inclusive attention adds bias construction and pair updates. Both speedup pairs use Original then Fused.

| Method | E2E ms | SD | Windows/s | E2E speedups | Core ms | Bias ms | Pair ms | Inclusive ms | Inclusive speedups | Allocated/reserved GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 762.38 | 0.87 | 1.312 | 1.000 / 0.773 | 182.20 | 5.01 | 10.94 | 198.16 | 1.000 / 0.112 | 9.865 / 12.877 |
| Fused | 589.01 | 0.64 | 1.698 | 1.294 / 1.000 | 9.89 | 1.31 | 10.97 | 22.17 | 8.937 / 1.000 | 9.865 / 13.627 |
| SSA50 | 585.80 | 0.48 | 1.707 | 1.301 / 1.005 | 5.96 | 1.30 | 11.00 | 18.27 | 10.848 / 1.214 | 9.865 / 13.627 |
| SSA25 | 583.44 | 0.46 | 1.714 | 1.307 / 1.010 | 3.36 | 1.30 | 11.01 | 15.67 | 12.642 / 1.415 | 9.865 / 13.627 |
| SSA12.5 | 582.09 | 0.41 | 1.718 | 1.310 / 1.012 | 2.07 | 1.30 | 11.02 | 14.40 | 13.762 / 1.540 | 9.865 / 13.627 |
| SSA6.25 | 582.04 | 0.45 | 1.718 | 1.310 / 1.012 | 1.44 | 1.30 | 11.03 | 13.77 | 14.392 / 1.610 | 9.865 / 13.627 |

Standard validation uses the timing panel. Developmental scores use Pilot 10 on 610 fold-4 windows, both orientations and 1,228 peaks.

| Method | Log r | Per-cell r | Spec r | Loss | Log2FC r | Direction | OLS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.15875952 | 0.15847985 | 0.05898072 | 0.0003508104 | 0.5115205 | 75.73% | 0.0480697 |
| Fused | 0.15879655 | 0.15851791 | 0.05898591 | 0.0003508050 | 0.5115991 | 75.73% | 0.0480789 |
| SSA50 | 0.15876558 | 0.15848349 | 0.05896445 | 0.0003508102 | 0.5119320 | 75.49% | 0.0480595 |
| SSA25 | 0.15875019 | 0.15845816 | 0.05900611 | 0.0003508128 | 0.5116234 | 75.41% | 0.0480996 |
| SSA12.5 | 0.15882856 | 0.15853664 | 0.05904286 | 0.0003508153 | 0.5113279 | 75.33% | 0.0483127 |
| SSA6.25 | 0.15881078 | 0.15854427 | 0.05888528 | 0.0003508611 | 0.5105480 | 75.41% | 0.0485319 |

Relative L2 error (%) against Original over all standard windows, after each complete Transformer block and after Softplus.

| Method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Fused | 0.0075 | 0.0299 | 0.0614 | 0.0767 | 0.0857 | 0.1114 | 0.1207 | 0.1326 | 0.1622 | 0.8836 |
| SSA50 | 0.6209 | 0.9203 | 1.2633 | 2.5199 | 2.6035 | 3.0714 | 3.1978 | 3.1535 | 3.3121 | 1.7253 |
| SSA25 | 1.2678 | 1.9199 | 2.7447 | 3.9816 | 4.0777 | 4.8397 | 5.0446 | 5.2348 | 5.9261 | 2.5900 |
| SSA12.5 | 2.0000 | 3.0262 | 4.4574 | 5.6072 | 5.7829 | 7.0251 | 7.3192 | 7.8141 | 9.0389 | 3.8703 |
| SSA6.25 | 2.8276 | 4.2552 | 6.4092 | 7.6105 | 7.9798 | 9.7752 | 10.2060 | 10.9905 | 12.6236 | 5.5388 |

Original maximum absolute discrepancy across standard metrics 0, and across individual Pilot 10 log2FC values 7.87e-07.
