# Pilot 30 | Fused backward at 1 Mb

**SSA retained a 1.144× end-to-end advantage after both backwards were fused.** It saved 1.687 seconds per eight-window batch, about 18.0% of the 9.345 seconds saved in P29 and 17.9% of the 9.406 seconds saved by the original implementations in this allocation. The time reduction against Dense fell from 43.1% to 12.6% in this run. Relative to P29's 1.738×, 19.6% of the speedup above parity remains.

Job 57320025 completed on one NVIDIA L40S in 19 min 44 s. DO and DF are Dense with original and fused backward. SO and SF are SSA 6.25% with original and fused backward. One temporary Axis-Contrast step 4,000 model was used throughout. The fingerprint matched after each configuration. No weights, checkpoints or optimizer state were updated.

## Measurements

P29 settings were retained, including seed 0, BF16 autocast, nine checkpointed blocks, 64 cells per window, eight windows per batch, gradient accumulation and clipping, and readout dropout off for the early batches. All arms reused the same 64 CNN feature sets, five in RAM and 59 memory-mapped from job-local storage. No Transformer outputs were cached. Each arm used two warmups, six clean batches, six matched component batches and two fine-grained batches. CUDA events separate phases with synchronization at window boundaries. Wall time includes clipping and small host overhead. The 1,000-step projection excludes cache construction, optimizer updates, validation and queue time.

The component table reports instrumented medians normalized to clean mean phase times following P29. Data and cache times are clean means. The CSV includes percentages. The CNN row includes embedding and residual sequence operations. Fused attention timing includes tiling, arithmetic and memory access together. Durations reflect the observed execution order and include dispatch gaps.


| Arm | Forward incl. I/O (s) | Backward (s) | Batch ± SD (s) | Peak GiB | GPU-h / 1k |
| --- | --- | --- | --- | --- | --- |
| DO | 5.053 | 16.780 | 21.840 ± 0.055 | 14.055 | 6.067 |
| DF | 4.927 | 8.442 | 13.374 ± 0.084 | 14.055 | 3.715 |
| SO | 4.674 | 7.753 | 12.433 ± 0.136 | 14.055 | 3.454 |
| SF | 4.709 | 6.973 | 11.688 ± 0.068 | 14.055 | 3.247 |

### Forward / backward milliseconds per batch

| Component | DO | DF | SO | SF |
| --- | --- | --- | --- | --- |
| Attention including replay | 299.2 / 10066.0 | 297.3 / 1707.9 | 28.6 / 1040.5 | 29.2 / 255.9 |
| Route and pool | 0.0 / 0.1 | 0.0 / 0.0 | 4.6 / 11.3 | 4.6 / 14.0 |
| Bias projection | 115.9 / 229.0 | 114.9 / 228.9 | 115.8 / 228.0 | 118.3 / 228.0 |
| QKV | 32.9 / 168.2 | 32.5 / 168.2 | 32.8 / 167.9 | 33.8 / 167.6 |
| LoRA linear branches | 24.5 / 93.6 | 24.2 / 92.9 | 24.3 / 92.2 | 25.1 / 92.6 |
| Other MHA | 92.7 / 114.5 | 91.6 / 114.4 | 91.7 / 113.7 | 94.0 / 113.7 |
| FFN | 128.5 / 270.3 | 127.2 / 271.6 | 127.9 / 269.8 | 130.6 / 269.9 |
| Pair updates | 659.2 / 1535.9 | 655.0 / 1541.0 | 659.3 / 1534.4 | 674.4 / 1535.1 |
| CNN decoder | 1925.7 / 4281.6 | 1910.5 / 4295.8 | 1923.2 / 4274.7 | 1898.8 / 4275.2 |
| Readout | 7.7 / 8.8 | 7.5 / 8.9 | 7.5 / 8.9 | 7.7 / 9.2 |
| Loss | 8.3 / 12.3 | 8.3 / 11.9 | 8.4 / 12.1 | 8.5 / 12.0 |
| Cache I/O | 1750.0 / 0.0 | 1650.1 / 0.0 | 1641.7 / 0.0 | 1675.8 / 0.0 |
| Target and cell loading | 8.5 / 0.0 | 8.2 / 0.0 | 8.4 / 0.0 | 8.2 / 0.0 |

### Attention backward detail in milliseconds

| Component | DO | DF | SO | SF |
| --- | --- | --- | --- | --- |
| b_core | 5572.81 | 380.83 | 803.27 | 104.45 |
| b_rebuild | 4493.20 | 0.00 | 237.24 | 0.00 |
| b_stats | 0.00 | 404.05 | 0.00 | 32.37 |
| b_dq_db | 0.00 | 335.58 | 0.00 | 28.72 |
| b_dk_dv | 0.00 | 583.92 | 0.00 | 46.19 |
| b_gist_kv | 0.00 | 0.00 | 0.00 | 39.70 |
| b_prepare | 0.00 | 2.38 | 0.00 | 2.38 |
| b_reduce | 0.00 | 1.18 | 0.00 | 2.08 |
| b_reroute | 0.11 | 0.00 | 6.64 | 7.15 |
| b_repool | 0.00 | 0.00 | 0.00 | 2.20 |

The b_core row includes activation checkpoint replay and remaining backward dispatch. In original arms it also contains the gradient computation through the reconstructed head graphs. Fused arms compute these gradients in the separate Triton rows. Zero b_rebuild in fused arms means no separate eager reconstruction. They recompute scores inside the statistics and derivative kernels.

## Verification

Each entry is relative L2 in percent / maximum absolute error. The LoRA row concatenates 72 tensors. Individual tensors are in errors.csv.

| Tensor | Dense vs P29 | Dense vs reference | SSA vs P29 | SSA vs reference |
| --- | --- | --- | --- | --- |
| output | 0.00000% / 0 | 0.01735% / 0.0004883 | 0.00000% / 0 | 0.00881% / 0.0004883 |
| dQ | 0.01699% / 0.0004883 | 0.01699% / 0.0004883 | 0.28418% / 0.0004883 | 0.28418% / 0.0004883 |
| dK | 0.36835% / 0.001221 | 0.36835% / 0.001221 | 0.51539% / 0.001465 | 0.36432% / 0.0009766 |
| dV | 0.03034% / 0.0009766 | 0.03034% / 0.0009766 | 0.49453% / 0.001953 | 0.02928% / 0.0009766 |
| dBias | 0.00880% / 0.0009766 | 0.00880% / 0.0009766 | 0.00533% / 0.0009766 | 0.00532% / 0.0009766 |
| LoRA | 0.18924% / 5.821e-11 | 0.18924% / 5.821e-11 | 0.30498% / 5.821e-11 | 0.21555% / 5.821e-11 |

The same P17 Triton forward was used in all runs. The core comparison used a seeded 8,192-token case with all eight heads active and a separate full-grid PyTorch reference with explicit masking. The LoRA check used the first real training window and the same forward activations with either P29, full-grid reference or Triton gradients. Worst individual LoRA relative error against P29 was 0.639% Dense and 0.858% SSA. Losses were identical for matched clean batches. All 80 trainable tensors had finite nonzero gradients. BF16 rounding and reduction order produce small differences. Agreement is numerical, not bitwise for gradients.

## Implementation and memory

The fused row pass reconstructs scaled QK plus compact pair bias, applies the 5 tanh softcap, and computes both the softmax normalizer and probability-weighted dP. A second pass calculates dQ and tile-reduced bias derivatives. Column programs accumulate dK and dV, followed by FP32 head reductions. The SSA path inverts the route graph, skips nonselected raw tiles and masks selected gists. It preserves the factor of 64 for gist mass and distributes pooled K/V and bias gradients by 1/64 and 1/4. Discrete top-k indices remain fixed for differentiation. Routing and mean preparation use PyTorch as in P29. The score and derivative kernels use Triton. The P29 backward was replaced with a hard error during fused execution. All 32 fused batches returned through 72 Triton backward invocations each, 2,304 total. Neither original arm entered the new backward.

Original head reconstruction took 4,493 ms for Dense and 237 ms for SSA. The isolated diagnostic passes measured 328 ms and 42 ms of expansion and expansion gradients, plus 394 ms of indexed gather and scatter for SSA. These overlap the main accounting. Fused statistics took 404 and 32 ms. Fused shared-gradient reductions took 1.18 and 2.08 ms. Per head the original combined FP32 score grid is 256 MiB Dense or 20 MiB SSA. One write and read of such a grid across 576 head calls represents 288 GiB or 22.5 GiB of logical traffic per batch. Triton avoids these full grids. It uses 0.5 MiB of FP32 row statistics and 40 MiB of BF16 per-head raw K/V gradients per layer call, plus smaller SSA buffers. These are logical sizes. Actual DRAM traffic and memory stalls were not independently measured. Whole-step peak allocated memory stayed essentially unchanged.

## Files

[Kernel](fused30.py) · [Reference](verify30.py) · [Profiling](measure.py) · [Launch script](profile.sbatch) · [Summary](summary.csv) · [Component shares](components.csv) · [Diagnostic timings](inner.csv) · [Raw events by batch](raw.csv) · [Tensor errors](errors.csv) · [Checks](checks.json)

The launch script runs from research/ssa_aceso/slurm. summarize.py takes the numeric Slurm job ID from this directory and writes the CSV and JSON reductions. The raw timing CSV uses coarse phase boundaries for clean batches, where f_decoder includes the entire sequence path and b_loss covers the entire backward pass. Use the detail passes for attribution.
