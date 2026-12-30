# Pilot 26 — Training-free single-window context extension

run-57255573 used one NVIDIA L40S with PyTorch 2.6.0+cu124 and BF16 autocast.
Official decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt at step 4,000, MD5 4d8d707380e201ef92e5336fe352a3ac. All 156 tensors matched.
The P24 fingerprint matched before inference and stayed unchanged. Fold 4 only.

Each 196,608 bp target has 163,840 or 425,984 bp per flank. The entire shorter input
matched the center of the longer one for every window. Native RoPE supports 8,192 tokens.
The pair grid grows from 256² to 512² with native relative features. Original Dense expands
each bias 16 × 16. Fused and sparse kernels index those tiles directly. The wrapper and
Local + Gist now derive dimensions from sequence length. With 64 tokens per block, 12.5%
keeps 8/64 or 16/128 blocks and 6.25% keeps 8/128. All nine layers run before the native
center crop with 8,192 bp decoder margins. Removing the margins and pooling at 32 bp gives
6,144 bins. Each configuration passed shape and finite-output checks before benchmarking.

## Efficiency

Five warmups and 64 synchronized uncached CUDA forwards each, one window and 64 cells.
A separate pass measures core, bias and pair updates. Their sum gives total attention.
Memory is peak allocated / reserved GiB. Speedup triples are core / total / end-to-end.
No short Original run was included.


| Method | Core ms | Bias ms | Pair ms | Total ms | E2E ms | SD ms | GiB | vs Original | vs Fused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 524 Fused | 9.861 | 1.376 | 11.066 | 22.303 | 586.520 | 0.882 | 9.865 / 13.607 | — | 1.000 / 1.000 / 1.000 |
| 524 SSA 12.5% | 2.057 | 1.379 | 11.059 | 14.496 | 579.487 | 0.410 | 9.865 / 13.607 | — | 4.793 / 1.539 / 1.012 |
| 1M Original | 721.155 | 30.889 | 82.896 | 834.940 | 1752.927 | 0.937 | 18.123 / 25.605 | 1.000 / 1.000 / 1.000 | 0.053 / 0.163 / 0.602 |
| 1M Fused | 38.223 | 14.680 | 82.927 | 135.830 | 1054.773 | 1.069 | 18.123 / 25.605 | 18.867 / 6.147 / 1.662 | 1.000 / 1.000 / 1.000 |
| 1M Local + Gist 12.5% | 6.471 | 14.677 | 82.903 | 104.050 | 1022.802 | 0.788 | 18.123 / 25.605 | 111.452 / 8.024 / 1.714 | 5.907 / 1.305 / 1.031 |
| 1M SSA 12.5% | 6.653 | 14.670 | 82.921 | 104.244 | 1023.427 | 0.709 | 18.123 / 25.605 | 108.394 / 8.010 / 1.713 | 5.745 / 1.303 / 1.031 |
| 1M SSA 6.25% | 4.158 | 14.685 | 82.900 | 101.743 | 1020.963 | 0.731 | 18.123 / 25.605 | 173.424 / 8.206 / 1.717 | 9.192 / 1.335 / 1.033 |

## Accuracy

Prediction r and relative L2 use same-length Fused Dense. ATAC uses the P24 float32 reductions.

| Method | L2 % | Pred r | Log r | Cell r | Spec r | Loss | Log2FC r | Direction % | OLS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 524 Fused | 0.0000 | 1.0000000 | 0.15879411 | 0.15829168 | 0.058649361 | 0.00035078794 | 0.5665603 | 79.80456 | 0.1038729 |
| 524 SSA 12.5% | 3.6835 | 0.9993420 | 0.15876073 | 0.15825561 | 0.058575425 | 0.00035078343 | 0.5665176 | 79.96743 | 0.1039259 |
| 1M Original | 0.8553 | 0.9999623 | 0.15923357 | 0.15878758 | 0.058531478 | 0.00035071449 | 0.5650024 | 79.88599 | 0.09920056 |
| 1M Fused | 0.0000 | 1.0000000 | 0.15918918 | 0.15874147 | 0.058552481 | 0.00035071716 | 0.5650196 | 79.88599 | 0.09920993 |
| 1M Local + Gist 12.5% | 4.2183 | 0.9993380 | 0.15904206 | 0.15858775 | 0.058344945 | 0.0003507467 | 0.5645976 | 80.21173 | 0.09961583 |
| 1M SSA 12.5% | 2.7468 | 0.9996340 | 0.15900961 | 0.15855455 | 0.058177367 | 0.00035074187 | 0.5651075 | 80.04886 | 0.09929172 |
| 1M SSA 6.25% | 3.8142 | 0.9993569 | 0.15913123 | 0.15866652 | 0.058126643 | 0.00035072368 | 0.5649599 | 80.21173 | 0.099556 |

## Context changes

Each row subtracts its short baseline from its long predictions. Pearson and relative L2
compare this change to the Fused change over all final ATAC bins and cells. RMS is in raw
prediction units. The 6.25% row changes both density and length.

All intervals are paired pointwise 95% percentiles from 2,000 draws with seed 20.
P24 float64 moments use the same 64 whole windows for every method and length.
Developmental estimates resample 610 windows containing 1,228 peak records with both
orientations and fixed panel depth normalization. The accompanying intervals.tsv includes
absolute estimates, within-length contrasts, timing and scaling intervals.


| Long | Short | Δ Pearson | Δ RMS | Δ L2 % |
| --- | --- | --- | --- | --- |
| 1M Fused | 524 Fused | 1 [1, 1] | 1.3363e-05 [1.174e-05, 1.492e-05] | 0 [0, 0] |
| 1M SSA 12.5% | 524 SSA 12.5% | 0.79357 [0.7604, 0.8239] | 1.4166e-05 [1.234e-05, 1.597e-05] | 66.385 [61.44, 71.5] |
| 1M SSA 6.25% | 524 SSA 12.5% | 0.84556 [0.8181, 0.8714] | 1.3815e-05 [1.21e-05, 1.542e-05] | 56.246 [51.56, 60.89] |

| Long minus short | log_r | per_cell_r | spec | loss |
| --- | --- | --- | --- | --- |
| 1M Fused − 524 Fused | 0.00041111 [0.0001718, 0.0006636] | 0.00044974 [0.0002172, 0.0006529] | -9.6875e-05 [-0.0005512, 0.000358] | -7.0774e-08 [-1.283e-07, -1.394e-08] |
| 1M SSA 12.5% − 524 SSA 12.5% | 0.00025823 [9.8e-06, 0.0005143] | 0.00029889 [2.932e-05, 0.0005406] | -0.00039806 [-0.0009066, 7.074e-05] | -4.1544e-08 [-1.128e-07, 3.485e-08] |
| 1M SSA 6.25% − 524 SSA 12.5% | 0.00037916 [0.000125, 0.0006335] | 0.00041095 [0.0001406, 0.0006417] | -0.00044878 [-0.0009982, 0.0001067] | -5.9736e-08 [-1.275e-07, 1.319e-08] |

| Long minus short | fc_r | direction | slope |
| --- | --- | --- | --- |
| 1M Fused − 524 Fused | -0.0015407 [-0.003234, 0.0002613] | 0.081433 [-0.6515, 0.8111] | -0.0046629 [-0.005265, -0.004082] |
| 1M SSA 12.5% − 524 SSA 12.5% | -0.0014101 [-0.00354, 0.0007424] | 0.081433 [-0.7521, 0.974] | -0.0046342 [-0.005342, -0.003987] |
| 1M SSA 6.25% − 524 SSA 12.5% | -0.0015577 [-0.003556, 0.0004921] | 0.2443 [-0.4906, 1.006] | -0.0043699 [-0.005027, -0.003774] |

| Long / short | Core | Total | E2E | Peak allocated |
| --- | --- | --- | --- | --- |
| 1M Fused / 524 Fused | 3.876 [3.873, 3.879] | 6.0901 [6.084, 6.097] | 1.7984 [1.798, 1.799] | 1.837 |
| 1M SSA 12.5% / 524 SSA 12.5% | 3.2337 [3.231, 3.236] | 7.1911 [7.18, 7.202] | 1.7661 [1.766, 1.766] | 1.837 |
| 1M SSA 6.25% / 524 SSA 12.5% | 2.0211 [2.019, 2.023] | 7.0186 [7.008, 7.029] | 1.7618 [1.762, 1.762] | 1.837 |

![Context scaling](pilot26/scaling.png)

![Paired accuracy changes](pilot26/accuracy.png)
