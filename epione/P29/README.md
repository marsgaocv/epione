# Pilot 29 | Training cost and kernel fairness

Job 57315268 completed on one L40S in 25 min 32 s. All three temporary copies started from the P28 initial Axis-Contrast checkpoint, step 4000. We replayed early P28 batches with readout dropout off, BF16 autocast, the same nine checkpointed blocks, 80 trainable tensors, seed 0, sampled cells, ATAC loss and paired developmental KL. Eight single-window passes accumulated gradients per batch. The model fingerprints matched before and after. No optimizer steps or checkpoint writes.

## Measurement

The 64-window slice is the first eight batches of the P28 epoch-zero permutation. Five cache entries per arm were in RAM and 59 memory-mapped on local storage according to the original index cutoff. CNN extraction and initial panel setup are outside steady-state batch time. Each arm used two warmup batches, six clean batches, six matched component passes and two finer backward passes. CUDA events on the same stream separate forward and backward, with synchronization at each window and wall-clock timing through gradient clipping. Peak allocated memory excludes optimizer state.

- [summary.csv](summary.csv) contains means and sample SD of clean batch times. Forward includes loading. [components.csv](components.csv) contains separate forward and backward milliseconds, percent of total and signed contribution to B minus C. Medians of instrumented component intervals are scaled to the corresponding clean mean phase times to limit the effect of occasional host stalls. Cache and data timings use clean means. Other includes synchronization, clipping and host overhead.
- [raw.csv](raw.csv) preserves individual timings. Clean passes use only coarse boundaries, so f_decoder encompasses the entire sequence path and b_loss encompasses all backward work in those rows. In detail passes the decoder includes embedders, final pooling and unassigned sequence operations. QKV and FFN exclude LoRA linear branches. LoRA scaling and addition stay with their parent. MHA other includes normalization, RoPE and output projection. Timing measures stream elapsed time including dispatch gaps.
- [inner.csv](inner.csv) is a separate two-batch diagnostic breakdown inside backward. Do not add it to components.csv. Its b_core covers checkpoint core replay and residual bookkeeping, b_rebuild covers residual head reconstruction including softcap and casts, and b_grad_pointwise groups remaining graph nodes and dispatch. The expand category includes general expansion reductions. Gathering includes indexing and scatter gradients. Forward gathers and bias tile reads occur inside Triton and cannot be separately timed without changing that kernel.
- [checks.json](checks.json) contains gradient checks, fingerprints and cache counts. [paired.csv](paired.csv) converts P28's existing B1 versus C1 bootstrap of the saved predictions to C minus B, reversing the error-gain signs and interval endpoints. There were 2,000 valid draws per metric, seed 20, 64 ATAC and 610 developmental windows with 1,228 peak-type records and fixed normalization. Intervals are pointwise.

## Audit and attribution

[P26](../../research/ssa_aceso/pilot/pilot26/run26.py) calls the [P17 Triton core](../../research/ssa_aceso/pilot/pilot17/kernels.py) through the [P28 autograd bridge](../P28/grad28.py). Both forward paths use two tiled passes, a tanh softcap, FP32 normalizers and BF16 probabilities. Neither stores a full score matrix. SSA uses pooled queries, keys, values and bias, top-k and a gist mask. Each head scores 512 raw keys and 128 gist slots per query at 1 Mb. Eight selected gist slots are masked. This is 640/8192 or 7.8125% of the computed scores, a 12.8-fold reduction before routing overhead.

Backward replays 72 checkpointed attention calls and also rebuilds 576 head graphs per batch. Both paths use eager PyTorch and torch.autograd.grad one head at a time. Neither has a fused backward. Both use BF16 operands and FP32 softcap and softmax, with FP32 summation of shared K/V gradients across heads. SSA recomputes discrete routes, differentiates through selected K/V and unselected gist means and treats top-k indices as fixed. Dense stores an 8192 by 8192 score grid per head, 256 MiB for one FP32 matrix. SSA uses 8192 by 640 combined logits, 20 MiB. Several intermediates exist, so these figures are per tensor. The score matrices are transient. Both 1 Mb profiles peaked at 14.054 GiB.

B minus C was 9.345 s per batch, 9.029 s in backward. Of this total, net forward attention saved 0.268 s. Backward head reconstruction saved 4.253 s and the remaining core including checkpoint replay saved 4.772 s, before extra routing. The finer passes found 0.555 s saved in head replay matmuls and 0.329 s in their gradient matmuls. The two softmax categories saved 1.850 s. SSA indexed gathers and associated gradients cost 0.389 s. These diagnostic estimates are separate from the main accounting.

The 0.884 s matrix-product difference is about 9.5% of observed savings. Including the net forward core and an estimated second copy for checkpoint replay gives about 1.42 s or 15% in matrix work plus the common tiled path. This is a descriptive subtotal, not a causal bound. Avoiding dense elementwise work and memory traffic is also a benefit of sparsity under these implementations. The effect of fusion cannot be separated from sparsity without a matched fused backward comparison. P28 inference used one forward with an uncached CNN. Its measured 1047.40 versus 1019.11 ms difference was 28.29 ms. P29 net forward attention savings were about 33.5 ms per window.

## Verification limits

An earlier run (57313991) stopped when one small SSA gradient norm differed by 1.50e-10 or 0.63%. The complete run recorded full gradient-vector errors and retained the original norm comparison as a diagnostic. All losses matched exactly and no norm exceeded the original tolerance in the complete run. Maximum full gradient relative L2 across matched probes was zero for Dense and 0.062% for SSA. The largest single-tensor SSA error was 1.364%. Indexed reductions can vary in floating-point accumulation order. The source of that variability was not isolated.

The independent full-length reference uses one active head with zero upstream gradients for the others and an explicit masked score grid. It uses the same routes and softcap. Relative L2 was at most 0.018% on outputs and 0.483% on gradients. This checks fixed-route numerical agreement, not the differentiability of discrete top-k selection. All 80 tensors received finite nonzero gradients in every measured batch.

## Detailed component table

All times are milliseconds per batch. Positive savings favor SSA. Backward includes recomputation. The share column divides component savings by 9,344.88 ms.

|Component|A ms (%)|B ms (%)|C ms (%)|Saved ms|Share %|
|---|---:|---:|---:|---:|---:|
|b_bias|27.45 (0.25)|228.76 (1.04)|228.36 (1.80)|0.40|0.00|
|b_core|1191.04 (11.04)|5565.03 (25.30)|793.10 (6.27)|4771.93|51.06|
|b_decoder|4297.88 (39.84)|4298.43 (19.54)|4290.53 (33.90)|7.89|0.08|
|b_ffn|113.31 (1.05)|270.79 (1.23)|270.53 (2.14)|0.26|0.00|
|b_lora|43.12 (0.40)|92.85 (0.42)|92.40 (0.73)|0.45|0.00|
|b_loss|11.65 (0.11)|12.53 (0.06)|12.16 (0.10)|0.37|0.00|
|b_mha_other|60.84 (0.56)|113.53 (0.52)|112.70 (0.89)|0.84|0.01|
|b_pair|223.36 (2.07)|1535.34 (6.98)|1531.97 (12.11)|3.36|0.04|
|b_pool|0.00 (0.00)|0.00 (0.00)|2.34 (0.02)|-2.34|-0.03|
|b_qkv|72.50 (0.67)|168.52 (0.77)|167.74 (1.33)|0.78|0.01|
|b_readout|8.35 (0.08)|8.44 (0.04)|8.65 (0.07)|-0.21|-0.00|
|b_rebuild|817.44 (7.58)|4491.45 (20.42)|238.00 (1.88)|4253.46|45.52|
|b_reroute|0.10 (0.00)|0.11 (0.00)|6.54 (0.05)|-6.43|-0.07|
|b_route|0.00 (0.00)|0.00 (0.00)|2.21 (0.02)|-2.21|-0.02|
|f_bias|10.65 (0.10)|115.31 (0.52)|116.85 (0.92)|-1.54|-0.02|
|f_cache|1725.88 (16.00)|1892.90 (8.60)|1882.72 (14.88)|10.18|0.11|
|f_core|84.08 (0.78)|301.93 (1.37)|29.20 (0.23)|272.72|2.92|
|f_data|8.36 (0.08)|8.45 (0.04)|8.32 (0.07)|0.14|0.00|
|f_decoder|1819.47 (16.87)|1938.71 (8.81)|1887.69 (14.92)|51.02|0.55|
|f_ffn|53.96 (0.50)|128.03 (0.58)|129.77 (1.03)|-1.74|-0.02|
|f_lora|13.10 (0.12)|24.17 (0.11)|24.45 (0.19)|-0.28|-0.00|
|f_loss|7.99 (0.07)|8.60 (0.04)|8.66 (0.07)|-0.06|-0.00|
|f_mha_other|71.80 (0.67)|91.87 (0.42)|92.53 (0.73)|-0.66|-0.01|
|f_pair|95.52 (0.89)|657.73 (2.99)|666.61 (5.27)|-8.88|-0.10|
|f_pool|0.00 (0.00)|0.00 (0.00)|2.32 (0.02)|-2.32|-0.02|
|f_qkv|17.93 (0.17)|32.60 (0.15)|33.01 (0.26)|-0.40|-0.00|
|f_readout|7.42 (0.07)|7.69 (0.03)|7.78 (0.06)|-0.09|-0.00|
|f_route|0.00 (0.00)|0.00 (0.00)|2.20 (0.02)|-2.20|-0.02|
|other|5.19 (0.05)|6.14 (0.03)|5.69 (0.04)|0.44|0.00|
|total|10788.42 (100.00)|21999.89 (100.00)|12655.02 (100.00)|9344.88|100.00|

## P28 paired results

|Panel|Metric|B|C|C minus B [95% CI]|
|---|---|---:|---:|---:|
|ATAC|log_r|0.15958417|0.15946918|-0.000114986 [-0.000307, 8.28189e-05]|
|ATAC|cell_r|0.15929347|0.15915852|-0.000134949 [-0.000301447, 5.7115e-05]|
|ATAC|MSE|2.1963754e-06|2.1964589e-06|8.35186e-11 [-6.9091e-11, 2.38996e-10]|
|ATAC|loss|0.00035044426|0.00035046497|2.07098e-08 [-1.95325e-08, 6.57661e-08]|
|ATAC|spec|0.061335192|0.061337891|2.69963e-06 [-0.000463123, 0.000431416]|
|Dev|fc_r|0.56770073|0.56866236|0.000961628 [-0.000748138, 0.00277344]|
|Dev|direction|81.514658|81.840391|0.325733 [-0.251309, 0.973335]|
|Dev|slope|0.069495762|0.069066776|-0.000428986 [-0.000710513, -0.00012472]|
|Dev|MSE|3.1617264|3.1634981|0.00177176 [-0.000163436, 0.0036465]|
