# Pilot 23 — Accuracy and efficiency

SSA gave the lowest error against Fused Dense at each tested density. At 512 tokens SSA achieved 3.88% relative L2, below Local at 2,048 tokens (4.02%) and Local + Gist at 1,024 (4.27%). Ground-truth results varied by metric. Local at 50% had the highest developmental correlation and SSA at 12.5% had the highest ATAC Log Pearson.

![Measured performance](pilot23/pareto.png)

See [all plots](pilot23/pareto.pdf) and [within-job timing](pilot23/relative.png). Rings mark non-dominated measurements.

All nine layers use the indicated method. Local uses a sliding per-token window. Local + Gist selects contiguous chunks per query block. SSA selects chunks by content. Gists represent only omitted chunks. The 64 fixed ATAC windows and 610 developmental windows with 1,228 peaks follow Pilot 19. Errors are pooled over all final ATAC predictions relative to the same saved Fused Dense array.

Job 57181216 verified unchanged weights. Timing came from jobs 57150432 (SSA), 57177611 (12.5% local variants) and 57181216 (remaining local variants). All used one L40S, BF16 autocast, batch one, 524,288 bp, five warmups, 64 synchronized measurements and uncached inference. Fused times were 589.01, 586.31 and 584.76 ms respectively. Speed uses each job’s own Fused measurement. The absolute end-to-end frontier is sensitive to cross-job variation. Total attention includes bias and pair updates.

| Method | Density% | Tokens | Gists | L2% | Core-ms | Total-ms | E2E-ms | GiB | Speed |
|---|---|---|---|---|---|---|---|---|---|
| Fused Dense | 100 | 4096 | 0 | 0 | 10.011066 | 22.365207 | 584.755458 | 9.865011 | 1 |
| Local | 6.25 | 256 | 0 | 19.057401 | 1.041633 | 13.402359 | 578.414445 | 9.865011 | 1.010963 |
| Local + Gist | 6.25 | 256 | 60 | 9.204268 | 1.300233 | 13.650363 | 578.149648 | 9.865011 | 1.011426 |
| SSA | 6.25 | 256 | 60 | 5.541975 | 1.437861 | 13.768018 | 582.043576 | 9.865011 | 1.011971 |
| Local | 12.5 | 512 | 0 | 12.474705 | 1.65544 | 14.143947 | 581.473616 | 9.865011 | 1.008323 |
| Local + Gist | 12.5 | 512 | 56 | 6.756157 | 1.91654 | 14.392259 | 581.749442 | 9.865011 | 1.007844 |
| SSA | 12.5 | 512 | 56 | 3.877551 | 2.071549 | 14.39871 | 582.092963 | 9.865011 | 1.011885 |
| Local | 25 | 1024 | 0 | 7.040041 | 2.942204 | 15.299267 | 579.893968 | 9.865011 | 1.008383 |
| Local + Gist | 25 | 1024 | 48 | 4.273592 | 3.231571 | 15.606467 | 580.026703 | 9.865011 | 1.008153 |
| SSA | 25 | 1024 | 48 | 2.603287 | 3.359408 | 15.673876 | 583.438649 | 9.865011 | 1.009551 |
| Local | 50 | 2048 | 0 | 4.019074 | 5.50645 | 17.867487 | 582.380563 | 9.865011 | 1.004078 |
| Local + Gist | 50 | 2048 | 32 | 2.315782 | 5.885457 | 18.229137 | 582.633505 | 9.865011 | 1.003642 |
| SSA | 50 | 2048 | 32 | 1.732007 | 5.963239 | 18.266813 | 585.798095 | 9.865011 | 1.005485 |

| Method | Density% | Log-r | Cell-r | Spec-r | FC-r | Direction% | Slope |
|---|---|---|---|---|---|---|---|
| Fused Dense | 100 | 0.158797 | 0.158518 | 0.058986 | 0.511599 | 75.732899 | 0.048079 |
| Local | 6.25 | 0.156799 | 0.156468 | 0.05859 | 0.509098 | 75.162866 | 0.05149 |
| Local + Gist | 6.25 | 0.158443 | 0.158216 | 0.058146 | 0.509814 | 75.895765 | 0.048722 |
| SSA | 6.25 | 0.158811 | 0.158544 | 0.058885 | 0.510548 | 75.407166 | 0.048532 |
| Local | 12.5 | 0.157868 | 0.15752 | 0.058931 | 0.512145 | 75.651466 | 0.050782 |
| Local + Gist | 12.5 | 0.158694 | 0.158413 | 0.058756 | 0.51016 | 75.407166 | 0.048484 |
| SSA | 12.5 | 0.158829 | 0.158537 | 0.059043 | 0.511328 | 75.325733 | 0.048313 |
| Local | 25 | 0.158559 | 0.158228 | 0.059453 | 0.512122 | 75.814332 | 0.049912 |
| Local + Gist | 25 | 0.158786 | 0.158507 | 0.059055 | 0.51104 | 75.162866 | 0.048291 |
| SSA | 25 | 0.15875 | 0.158458 | 0.059006 | 0.511623 | 75.407166 | 0.0481 |
| Local | 50 | 0.158613 | 0.158297 | 0.059393 | 0.513178 | 75.2443 | 0.049164 |
| Local + Gist | 50 | 0.158715 | 0.158433 | 0.059083 | 0.511893 | 75.488599 | 0.048182 |
| SSA | 50 | 0.158766 | 0.158483 | 0.058964 | 0.511932 | 75.488599 | 0.04806 |

## Matched fidelity

At an error ceiling of 5.542% the smallest tested token counts were SSA 256, Local + Gist 1,024 and Local 2,048. Their attention times were 13.77, 15.61 and 17.87 ms. Piecewise-linear estimates at that exact error for Local + Gist and Local are 762 and 1,532 tokens and 14.99 and 16.57 ms. Estimates use adjacent non-dominated observations within each sparse method, without extrapolation or a dense endpoint. Fractional budgets are illustrative.

[Measurements](pilot23/measurements.csv) · [Frontiers](pilot23/frontiers.csv) · [Matched costs](pilot23/matched_cost.csv) · [Matched errors](pilot23/matched_error.csv)
