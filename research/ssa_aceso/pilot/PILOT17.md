# Pilot 17 | run-57115443

Mouse ACESO step 14,500, one L40S, BF16 tensor-core products and FP32 score operations. The original forward pass supplied post-RoPE Q and K, normalized V and the bias for all nine layers in each of the 64 fixed fold-4 windows. Original offline attention matched the projection input bit for bit on all 576 real cases. The checkpoint fingerprint was unchanged.

All latencies are per layer. Three warmups precede each timed group. CUDA events time 32 repeats per real case and 12 repeats per synthetic case. Mean errors and cosine similarities use the flattened pre-output-projection tensor, computed separately per case. Incremental allocated memory is the maximum above resident inputs during that stage, including the result. Bias storage is reported separately.

The tiled dense and sparse kernels recompute scores for a second pass, using a fixed softmax shift of 5 for bounded logits and BF16 normalized weights for AV. All paths use 1/sqrt(128), additive bias and 5 tanh(x/5). Each compact bias element represents the exact 16 by 16 repeat in the original. The compressed form is checked on every call. Dense attention bias expansion is avoided by both tiled kernels.

SSA routes each 64-query block per head using mean post-RoPE Q and K and mean bias. It gathers selected raw K and V inside the kernel. Unselected chunks contribute a single mean K and V each, mean key-side bias per query tile, and a multiplicity factor of 64 after soft-capping. This approximates within-chunk variation. Pooling, routing, masking and indexed loads are included. Sparsity labels are fractions of raw tokens retained, excluding gist work. No full-resolution sparse score matrix is created.


## Real 4,096-token activations

| Method | Core ms | With bias ms | Core peak MiB | Relative L2 | Cosine | Core speedup | Estimated pipeline ms | Speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 20.30874 | 20.92762 | 1536.000 | 0.00000000 | 1.000000000 | 1.000 | 763.313 | 1.00000 |
| Fused dense | 1.09378 | 1.24383 | 34.500 | 0.00003744 | 0.999999999 | 18.567 | 587.105 | 1.30013 |
| SSA 6.25% | 0.17986 | 0.32990 | 35.086 | 0.14422859 | 0.988052868 | 112.915 | 578.906 | 1.31854 |
| SSA 12.5% | 0.23248 | 0.38252 | 35.102 | 0.10410343 | 0.993395969 | 87.356 | 579.378 | 1.31747 |
| SSA 25% | 0.37468 | 0.52472 | 35.133 | 0.06820396 | 0.996858532 | 54.203 | 580.654 | 1.31457 |
| SSA 50% | 0.66249 | 0.81253 | 35.195 | 0.03530253 | 0.998934461 | 30.655 | 583.236 | 1.30876 |

Pilot 16 measured 763.313 ms end to end, 182.199 ms for the nine attention cores and 5.045 ms for their bias modules. Estimates scale those two terms by their respective offline time ratios. Other work including pair updates stays fixed. Layerwise errors use original inputs at every layer. No full-model replacement was run.

## Fused numerical check

| Panel | Passed | Max relative L2 | Min cosine | Max absolute difference |
| --- | --- | --- | --- | --- |
| Real | 576/576 | 5.771615136405102e-05 | 0.9999999983344732 | 0.03125 |
| Synthetic | 15/15 | 6.84051190076899e-05 | 0.99999999766037 | 0.0078125 |

Acceptance requires relative L2 at most 0.01 and cosine at least 0.9999 for each case.

## Relative L2 by real layer

| Layer | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00000000 | 0.00003463 | 0.10851905 | 0.07713021 | 0.04900248 | 0.02410444 |
| 2 | 0.00000000 | 0.00004143 | 0.14085558 | 0.10634726 | 0.07080095 | 0.03493690 |
| 3 | 0.00000000 | 0.00003593 | 0.14376542 | 0.10347752 | 0.06495607 | 0.03015368 |
| 4 | 0.00000000 | 0.00003859 | 0.24892427 | 0.20448980 | 0.16026635 | 0.10984765 |
| 5 | 0.00000000 | 0.00003846 | 0.12388560 | 0.05852493 | 0.02828502 | 0.01058498 |
| 6 | 0.00000000 | 0.00003405 | 0.12196591 | 0.08996735 | 0.05688279 | 0.02472018 |
| 7 | 0.00000000 | 0.00003989 | 0.11793398 | 0.07649631 | 0.04164769 | 0.01709172 |
| 8 | 0.00000000 | 0.00003605 | 0.17385333 | 0.13082469 | 0.08400387 | 0.03989644 |
| 9 | 0.00000000 | 0.00003793 | 0.11835414 | 0.08967276 | 0.05799043 | 0.02638681 |

## Cosine by real layer

| Layer | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.00000000 | 1.00000000 | 0.99380240 | 0.99685705 | 0.99872869 | 0.99969158 |
| 2 | 1.00000000 | 1.00000000 | 0.98982594 | 0.99416420 | 0.99737988 | 0.99934686 |
| 3 | 1.00000000 | 1.00000000 | 0.98880267 | 0.99417862 | 0.99770041 | 0.99949502 |
| 4 | 1.00000000 | 1.00000000 | 0.96767165 | 0.97826296 | 0.98661017 | 0.99368833 |
| 5 | 1.00000000 | 1.00000000 | 0.99185398 | 0.99817446 | 0.99956665 | 0.99993780 |
| 6 | 1.00000000 | 1.00000000 | 0.99218117 | 0.99574585 | 0.99829886 | 0.99967389 |
| 7 | 1.00000000 | 1.00000000 | 0.99223683 | 0.99676587 | 0.99906379 | 0.99984002 |
| 8 | 1.00000000 | 1.00000000 | 0.98365115 | 0.99073301 | 0.99618104 | 0.99911233 |
| 9 | 1.00000000 | 1.00000000 | 0.99245002 | 0.99568170 | 0.99819729 | 0.99962431 |

## Core latency in ms by real layer

| Layer | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.29889446 | 1.15374702 | 0.18130497 | 0.23919366 | 0.38950850 | 0.69331475 |
| 2 | 20.31298291 | 1.10197602 | 0.18004150 | 0.23302181 | 0.37370711 | 0.66330550 |
| 3 | 20.30577594 | 1.08554136 | 0.18034269 | 0.23224625 | 0.37166278 | 0.65837181 |
| 4 | 20.30860071 | 1.11190442 | 0.17947384 | 0.23495456 | 0.38176675 | 0.67563466 |
| 5 | 20.31310607 | 1.09296578 | 0.17962889 | 0.23396241 | 0.37762358 | 0.66480609 |
| 6 | 20.31163436 | 1.09267919 | 0.17958309 | 0.23414991 | 0.37630099 | 0.66019458 |
| 7 | 20.30610974 | 1.07567045 | 0.17961397 | 0.23126376 | 0.37128808 | 0.65416611 |
| 8 | 20.31104998 | 1.07228427 | 0.17950231 | 0.22744355 | 0.36719664 | 0.65069925 |
| 9 | 20.31051505 | 1.05729023 | 0.17923820 | 0.22610037 | 0.36308161 | 0.64188660 |

## Maximum incremental MiB by real layer

| Layer | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 2 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 3 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 4 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 5 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 6 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 7 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 8 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |
| 9 | 1536.00000000 | 34.50000000 | 35.08593750 | 35.10156250 | 35.13281250 | 35.19531250 |

Synthetic inputs use Gaussian projections with layer 5 normalization and rotary encoding, plus random pair features passed through its bias module. These are scaling checks only.

## Synthetic scaling, Core ms

| Tokens | Cases | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 3 | 0.3745253 | 0.1453227 | 0.1897449 | 0.1918009 | 0.1922560 | 0.1941884 |
| 2048 | 3 | 5.0190222 | 0.3159387 | 0.1943342 | 0.1953796 | 0.1984444 | 0.2368249 |
| 4096 | 3 | 20.2949688 | 1.1952640 | 0.1999404 | 0.2511351 | 0.4065547 | 0.7176267 |
| 8192 | 3 | 80.3940642 | 4.7363475 | 0.5566631 | 0.8626924 | 1.4701573 | 2.6915271 |
| 16384 | 3 | 320.4940482 | 18.4067678 | 1.8155209 | 2.9973360 | 5.4057529 | 10.3064987 |

## Synthetic scaling, Maximum incremental MiB

| Tokens | Cases | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 3 | 96.0000000 | 8.6250000 | 8.6923828 | 8.6933594 | 8.6953125 | 8.6992188 |
| 2048 | 3 | 384.0000000 | 17.2500000 | 17.4375000 | 17.4414062 | 17.4492188 | 17.4648438 |
| 4096 | 3 | 1536.0000000 | 34.5000000 | 35.0859375 | 35.1015625 | 35.1328125 | 35.1953125 |
| 8192 | 3 | 6144.0000000 | 69.0000000 | 71.0156250 | 71.0781250 | 71.2031250 | 71.4531250 |
| 16384 | 3 | 24576.0000000 | 138.9960938 | 147.4023438 | 147.6523438 | 148.1523438 | 149.1523438 |

## Synthetic scaling, Relative L2

| Tokens | Cases | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 3 | 0.0000000 | 0.0000469 | 0.7768643 | 0.7375329 | 0.6069858 | 0.4040535 |
| 2048 | 3 | 0.0000000 | 0.0000519 | 0.6351365 | 0.5856541 | 0.4708881 | 0.3100771 |
| 4096 | 3 | 0.0000000 | 0.0000562 | 0.4830650 | 0.4373825 | 0.3480155 | 0.2276630 |
| 8192 | 3 | 0.0000000 | 0.0000570 | 0.3502793 | 0.3138837 | 0.2493301 | 0.1632085 |
| 16384 | 3 | 0.0000000 | 0.0000621 | 0.2381936 | 0.2111978 | 0.1672423 | 0.1093447 |

## Synthetic scaling, Cosine

| Tokens | Cases | Original | Fused dense | SSA 6.25% | SSA 12.5% | SSA 25% | SSA 50% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | 3 | 1.0000000 | 1.0000000 | 0.7476368 | 0.7764627 | 0.8411909 | 0.9238732 |
| 2048 | 3 | 1.0000000 | 1.0000000 | 0.8248697 | 0.8504216 | 0.8991505 | 0.9539484 |
| 4096 | 3 | 1.0000000 | 1.0000000 | 0.8931857 | 0.9116826 | 0.9425244 | 0.9746704 |
| 8192 | 3 | 1.0000000 | 1.0000000 | 0.9416012 | 0.9528299 | 0.9697872 | 0.9868505 |
| 16384 | 3 | 1.0000000 | 1.0000000 | 0.9721958 | 0.9780777 | 0.9861743 | 0.9940558 |

## Bias only, including normalization and projection

| Input | Expanded ms | Compact ms | Expanded MiB | Compact MiB | Expanded peak MiB | Compact peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Real | 0.61888 | 0.15004 | 256.00000 | 1.00000 | 272.00000 | 64.00049 |
| 1024 | 0.11978 | 0.10799 | 16.00000 | 0.06250 | 17.00000 | 4.00049 |
| 2048 | 0.12276 | 0.10561 | 64.00000 | 0.25000 | 68.00000 | 16.00049 |
| 4096 | 0.61910 | 0.12108 | 256.00000 | 1.00000 | 272.00000 | 64.00049 |
| 8192 | 3.46960 | 1.62500 | 1024.00000 | 4.00000 | 1088.00000 | 256.00049 |
| 16384 | 14.22173 | 6.75633 | 4096.00000 | 16.00000 | 4352.00000 | 1024.00049 |
