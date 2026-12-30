# Pilot 9 DNA-only controls

Job 56675546 trained two controls and benchmarked them alongside frozen ACESO and the unchanged Pilot 8 checkpoint from job 56661118. All use the same fixed mouse validation windows and cells. Both runs matched the original 8,000 training draws, readout fingerprint and step-zero predictions.

P9-A applies a 1536 to 128 to 1536 GELU MLP to each 64-token mean independently. A zero-initialized output bias matches the active parameter count exactly. P9-B uses the exact initial query, key, value and output weights of P8. Its 96 normalized queries use scale 4.002770972681434 and attend to all 6,144 tokens through four 16-dimensional SDPA heads. Both use a zero-initialized scalar gate and the frozen ACESO readout.

![Training and validation](pilot9-curves.png)

## Fixed-panel metrics

|Model|Step|Log Pearson|Per-cell Pearson|Specificity r|Training loss|Validation loss|Gate|
|---|---|---|---|---|---|---|---|
| Frozen | NA | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00030854338547 | 0.00035081035458 | NA |
| P8 SSA | 0 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00030854338547 | 0.00035081035458 | 0 |
| P9-A MLP | 0 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00030854338547 | 0.00035081035458 | 0 |
| P9-B Dense | 0 | 0.15875951946 | 0.15847985446 | 0.05898072198 | 0.00030854338547 | 0.00035081035458 | 0 |
| P8 SSA | 100 | 0.15898224711 | 0.1585393548 | 0.060960426927 | 0.00030847862945 | 0.00035072682658 | 0.006049929 |
| P9-A MLP | 100 | 0.15920495987 | 0.15882501006 | 0.060937747359 | 0.00030846896698 | 0.00035071198363 | -0.009745499 |
| P9-B Dense | 100 | 0.15911436081 | 0.15871292353 | 0.060646757483 | 0.00030848910683 | 0.00035073730396 | 0.006823025 |
| P8 SSA | 250 | 0.1593529135 | 0.1589320451 | 0.060500748456 | 0.00030845805304 | 0.00035070104059 | 0.00775271 |
| P9-A MLP | 250 | 0.15942400694 | 0.15899328887 | 0.060654655099 | 0.00030845322181 | 0.00035069242585 | -0.01302624 |
| P9-B Dense | 250 | 0.15926638246 | 0.15883584321 | 0.060548644513 | 0.00030845671427 | 0.00035070269951 | 0.009805398 |
| P8 SSA | 500 | 0.15934579074 | 0.15895670652 | 0.060704242438 | 0.0003084554919 | 0.00035071396269 | 0.007782641 |
| P9-A MLP | 500 | 0.15945257246 | 0.15905226767 | 0.06076528132 | 0.0003084440832 | 0.00035068939906 | -0.01348807 |
| P9-B Dense | 500 | 0.15935812891 | 0.15896317363 | 0.060754463077 | 0.0003084531636 | 0.00035070069134 | 0.01000519 |
| P8 SSA | 1000 | 0.15932974219 | 0.15895146132 | 0.060601480305 | 0.00030845720903 | 0.00035072266473 | 0.00899849 |
| P9-A MLP | 1000 | 0.15948945284 | 0.1591130197 | 0.060622081161 | 0.00030843893182 | 0.00035068966099 | -0.01764878 |
| P9-B Dense | 1000 | 0.15931084752 | 0.15893520415 | 0.060561276972 | 0.00030845651054 | 0.00035071012098 | 0.01105174 |

## Matched benchmark

Single L40S, cached GPU DNA features and cell states, including the original cell-conditioned readout. One window with 64 cells per inference, 32 warmup calls and 256 timed calls. Training uses eight sequential windows with 64 cells each, loss, gradient accumulation and clipping, five warmup batches and 40 timed batches. Timers use CUDA synchronization before and after each series. Peak memory is allocated GPU memory with the eight resident panel examples. Benchmarks exclude feature extraction, data transfer and optimizer updates. All three sets of checkpoint weights were verified unchanged. P8 repeats attention across the cell axis. Both controls share one DNA update across cells. These implementation timings cannot isolate the cost of sparsity.

|Model|Active parameters|Training windows/s|Training peak MiB|Inference ms/window|Inference peak MiB|
|---|---|---|---|---|---|
| Frozen | 0 | NA | NA | 0.3472 | 346.39 |
| P8 SSA | 394753 | 53.014 | 1556.43 | 5.4713 | 1161.29 |
| P9-A MLP | 394753 | 698.789 | 365.93 | 0.5254 | 347.89 |
| P9-B Dense | 393217 | 474.475 | 368.90 | 0.8155 | 347.89 |

## Actual training

These are the full 1,000 optimizer steps with sampling, transfers and AdamW. The final column includes five evaluations and checkpoint writing after caching. P8 comes from its original job on the same GPU model. P9-A and P9-B shared the feature extraction.

|Model|Step ms|Windows/s|Training seconds|With evaluations (s)|
|---|---|---|---|---|
| P8 SSA | 197.429 | 40.521 | 197.429 | 221.581 |
| P9-A MLP | 51.013 | 156.821 | 51.013 | 66.272 |
| P9-B Dense | 57.796 | 138.418 | 57.796 | 73.258 |

Pilot 9 elapsed through benchmarks 535.9 s. Shared extraction peak 9.905 GiB.
