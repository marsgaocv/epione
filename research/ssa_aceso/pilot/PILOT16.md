# Pilot 16 | run-57106954

Original mouse ACESO step 14,500 on one L40S, one 524,288 bp window and 64 fixed cell embeddings per forward pass. BF16 autocast, evaluation mode, forward strand, no gradients or DNA feature reuse. Includes DNA through final predictions, excludes data loading and host transfers. Original checkpoint weights were verified by fingerprint. Ten warmups, then six alternating rounds of 64 uninstrumented and 64 segmented passes each. Instrumented predictions matched the uninstrumented output exactly on the smoke check.

Uninstrumented CUDA event mean 763.3133 ms, median 763.8605 ms, SD 1.3795 ms. Segmented mean 763.7461 ms (+0.057%). Component percentages use the segmented total. The tower subtotal contains the seven rows directly below it. No parent times are added to their children.

PyTorch memory was measured separately over 64 windows. Each peak includes all live tensors. Local growth is the largest peak minus entry within a single invocation, including workspaces. For the tower subtotal this is relative to tower entry. Reserved memory is the allocator pool. Memory columns are non-additive.

## Measured CUDA events and allocator peaks

| Stage | Mean ms | % | Peak allocated MiB | Peak reserved MiB | Local growth MiB | Above baseline MiB |
| --- | --- | --- | --- | --- | --- | --- |
| CNN encoder | 318.3430 | 41.6818 | 10101.77 | 13186.00 | 8470.90 | 8470.90 |
| Transformer subtotal | 215.4760 | 28.2130 | 5320.86 | 13186.00 | 1914.00 | 3690.00 |
| QKV projections | 2.3381 | 0.3061 | 3795.93 | 13186.00 | 24.00 | 2165.06 |
| Dense sequence attention | 182.1986 | 23.8559 | 5320.86 | 13186.00 | 1536.00 | 3690.00 |
| Output projection | 1.2171 | 0.1594 | 4862.87 | 13186.00 | 30.00 | 3232.00 |
| Pair update | 10.8634 | 1.4224 | 3706.87 | 13186.00 | 256.00 | 2076.00 |
| Bias construction | 5.0452 | 0.6606 | 3754.87 | 13186.00 | 272.00 | 2124.00 |
| FFN | 7.2883 | 0.9543 | 3858.87 | 13186.00 | 96.00 | 2228.00 |
| Other tower | 6.5253 | 0.8544 | 4868.87 | 13186.00 | 48.31 | 3238.00 |
| CNN decoder | 179.9059 | 23.5557 | 7600.98 | 13186.00 | 4130.61 | 5970.11 |
| 128 bp embedding | 0.3545 | 0.0464 | 3519.63 | 13186.00 | 68.76 | 1888.76 |
| 1 bp embedding + 32 bp pooling | 49.5236 | 6.4843 | 9086.38 | 13186.00 | 4992.01 | 7455.51 |
| Cell readout | 0.1431 | 0.0187 | 1687.99 | 13186.00 | 21.13 | 57.13 |
| Full pipeline | 763.7461 | 100.0000 | 10101.77 | 13186.00 | 8470.90 | 8470.90 |

Uninstrumented baseline 1630.87 MiB, peak allocated 10101.77 MiB, reserved 13186.00 MiB.

Dense attention spans the two matrix multiplies, scaling, bias application, soft cap, softmax, casts and head merge. Separate pair updates include row attention. Bias construction includes expansion. Other tower includes Q/K/V normalization, RoPE, residuals, organism conditioning and boundary work. FFN includes its internal normalization. Output projection is the MHA linear layer. Embedding times include post-decoder pooling where indicated.

## Idealized acceleration of dense attention only

| Attention factor | Estimated ms | Speedup | Latency saved % |
| --- | --- | --- | --- |
| 2 | 672.266 | 1.13543x | 11.928 |
| 4 | 626.742 | 1.21791x | 17.892 |
| 10 | 599.427 | 1.27340x | 21.470 |
| inf | 581.218 | 1.31330x | 23.856 |

Amdahl estimate uses the plain baseline and attention share 0.2385592. All other operations and tensor contracts are held fixed, with zero added sparse routing cost. No sparse model was run.

Allocator replay reached 10101.59 MiB against 10101.77 MiB directly measured. Peak-triggering allocation 3077.82 MiB. Stack convolutions.py:49 forward / _alphagenome.py:69 forward / convolutions.py:70 forward / convolutions.py:85 forward / model.py:37 forward.

## PyTorch profiler cross-check, three additional passes

| Component | Mean self CUDA ms |
| --- | --- |
| CNN encoder | 317.5743 |
| Other tower | 5.9439 |
| Pair update | 9.0519 |
| Bias construction | 4.9769 |
| QKV projections | 2.1855 |
| Dense sequence attention | 182.1694 |
| Output projection | 1.1768 |
| FFN | 7.0923 |
| 128 bp embedding | 0.3196 |
| CNN decoder | 178.8668 |
| Cell readout | 0.1264 |

Summed self-device times are a separate kernel accounting check. They exclude gaps. Dense operators by self CUDA time include aten::add (67.4732 ms), aten::copy_ (33.7428 ms), aten::div (28.5730 ms), aten::tanh (14.7233 ms), aten::mul (14.6735 ms), aten::_softmax (14.6433 ms), aten::bmm (8.3403 ms), P16/dense (0.0000 ms), aten::permute (0.0000 ms), aten::as_strided (0.0000 ms).

## Peak memory bound

The live peak is in the 768-channel, width-5 convolution in the encoder DNA embedder, before the first transformer block. The allocation that triggers it is consistent with a convolution workspace. The trace also shows the padded input, GELU result and other convolution tensors alive together. The replay uses recorded request sizes, while the peak counters include allocator rounding. The counters are authoritative.


## Largest concurrent requests at peak

| MiB | Source |
| --- | --- |
| 3077.819 | convolutions.py:49 forward / _alphagenome.py:69 forward |
| 1536.012 | functional.py:5209 pad / convolutions.py:47 forward |
| 1536.000 | layers.py:12 gelu / convolutions.py:70 forward |
| 768.006 | convolutions.py:49 forward / _alphagenome.py:69 forward |
| 768.000 | _alphagenome.py:69 forward / convolutions.py:84 forward |
| 768.000 | convolutions.py:49 forward / _alphagenome.py:69 forward |

A change restricted to dense attention cannot remove any allocations at the earlier encoder peak. The most optimistic reduction in pipeline peak allocated memory is 0.00 MiB. Dense attention's largest local increase is 1536.00 MiB. Even that includes required output and intermediate storage. Reserved memory reflects allocator reuse, so no reduction in reserved memory is assumed.

The profiler's CPU-parent aggregation omitted the 1 bp embedding and pooling interval. The complete partition is from CUDA events. GPU annotations in the raw trace overlap device kernels and are excluded from the self-time accounting. The dense path had 54 batched matrix multiplies and 27 softmax calls over three profiles. Replacing all dense operations would require skipping off-route bias application, soft-capping, normalization, casts and copies as well as score and value products. Bias generation is separate and held fixed. Sparse selection, gathering and attention still cost time.

