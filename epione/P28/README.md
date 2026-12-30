# Pilot 28 | Transformer LoRA and readout

The three full runs used independent copies of the official step 4,000 checkpoint and 1,000 updates each. A is 524 kb Fused Dense, B is 1 Mb Fused Dense and C is 1 Mb SSA 6.25%. Readout parameters numbered 1,937,281 in both pilots. P28 added 972,288 parameters in 72 LoRA tensors across all nine layers, for 2,909,569 total. Only the CNN encoder outputs and cropped skips were cached. Each run recorded 320 encoder calls and 9,600 cache hits. The Transformer and decoder ran on every training example.

The same 8,000 sampled windows, 64 cells per window, 3,990 paired examples, seed 0, batch of eight, losses and readout dropout schedule were used as in P27. ACESO AdamW used 0.0002 for LoRA with weight decay 0.000001, the original readout groups, 200 warmup steps, linear decay and gradient clipping at 1.

## Verification

The initial cache implementation failed baseline checks before optimization. The corrected cache preserves strides. Smoke job 57279244 verified both kernels against a masked reference on 1,024 tokens. The custom backward recomputes one head at a time, holds discrete routes fixed and differentiates selected tokens, unselected gist means and bias. Maximum gradient relative L2 errors were 0.324% dense and 0.549% sparse. Two optimizer steps per full-size arm took 11.31, 21.90 and 12.66 seconds per step and peaked at 11.76, 14.09 and 14.09 GiB. Smoke weights were discarded.

All full runs matched P27 initial ATAC predictions exactly. All 80 tensors had finite positive gradient norms at steps 1, 2, 100, 200, 250, 500 and 1000. All changed. Frozen parameter checks passed after training. The development panel was scored on both strands in 610 fold-4 windows with 1,228 records. The untuned developmental baseline uses P27's verified predictions for the identical official weights and inputs.

The already-running GPU processes exited with a TypeError after writing fc.tsv because a strand prediction shadowed a path. The source now uses strand_pred. The post-development fingerprint check did not run. Report job 57280106 independently checked all panels, step counts, gradients and endpoints, including reconstructing every Log2FC from totals.npz within 1e-12. Developmental elapsed time is approximate, from the cells event to window 610. No runs were repeated for this error.

## Reading the files

- In paired/, suffix 0 means trained P27 and 1 means trained P28. In the top directory, 0 means the official starting weights and 1 means trained P28. The overall and subgroup tables include same-arm gains, between-arm comparisons and changes in those contrasts. Positive gain means lower error for loss and MSE. Direction uses percentage points.
- Both reports use 2,000 paired whole-window bootstrap draws with seed 20. ATAC uses 64 windows and developmental scores use fixed panel normalization. Confidence intervals are pointwise. Subgroup adjusted p values use P27's centered maximum standardized change within each panel. The paired report includes 2,400 eligible ATAC and 501 developmental tests.
- context.csv compares C minus A to B minus A. The C contrast changes both attention and length. ATAC uses raw rates and development uses Log2FC. The context rows labeled change are differences between endpoints.
- curves.png overlays P28 solid and P27 dashed. Training losses show 50-step rolling means. Validation curves use P27 checkpoint reductions. Overall CSV estimates use float64 pooled moments. Training GPU-hours exclude preprocessing, validation and inference. Peak GiB measures allocated GPU memory.

## Paired estimates at step 1,000

Values are P28 minus P27 with paired 95% intervals. Negative loss or MSE means lower error.

|Panel|Metric|Arm|P27|P28|Difference [95% CI]|
|---|---|---|---|---|---|
|ATAC|log_r|A|0.15966812|0.1594306|-0.00023752 [-0.00040015, -5.9723e-05]|
|ATAC|log_r|B|0.15976141|0.15958417|-0.00017725 [-0.00030221, -4.8409e-05]|
|ATAC|log_r|C|0.15965271|0.15946918|-0.00018353 [-0.00036668, -1.1297e-06]|
|ATAC|cell_r|A|0.15936715|0.15912495|-0.0002422 [-0.00037647, -6.8916e-05]|
|ATAC|cell_r|B|0.15948387|0.15929347|-0.0001904 [-0.0002997, -5.2308e-05]|
|ATAC|cell_r|C|0.15935247|0.15915852|-0.00019394 [-0.00035335, -2.4897e-06]|
|ATAC|MSE|A|2.196312e-06|2.1964863e-06|1.7428e-10 [3.9129e-11, 3.1772e-10]|
|ATAC|MSE|B|2.1962553e-06|2.1963754e-06|1.2009e-10 [2.2909e-11, 2.3362e-10]|
|ATAC|MSE|C|2.1963374e-06|2.1964589e-06|1.2151e-10 [-1.7602e-11, 2.8026e-10]|
|ATAC|loss|A|0.00035042395|0.00035043703|1.3077e-08 [-1.5705e-08, 4.3483e-08]|
|ATAC|loss|B|0.00035044412|0.00035044426|1.3643e-10 [-3.098e-08, 3.1916e-08]|
|ATAC|loss|C|0.0003504613|0.00035046497|3.6708e-09 [-2.8766e-08, 3.7929e-08]|
|ATAC|spec|A|0.061542032|0.061387819|-0.00015421 [-0.00041818, 0.00010189]|
|ATAC|spec|B|0.061414441|0.061335192|-7.925e-05 [-0.00033308, 0.00017095]|
|ATAC|spec|C|0.061360244|0.061337891|-2.2353e-05 [-0.00028518, 0.00026052]|
|Dev|fc_r|A|0.567829|0.56825663|0.00042763 [-0.00086116, 0.0016427]|
|Dev|fc_r|B|0.56678573|0.56770073|0.000915 [-0.00024031, 0.0020451]|
|Dev|fc_r|C|0.56781753|0.56866236|0.00084482 [-0.00039125, 0.0019918]|
|Dev|direction|A|81.677524|81.840391|0.16287 [-0.31476, 0.62451]|
|Dev|direction|B|81.514658|81.514658|0 [-0.4831, 0.47328]|
|Dev|direction|C|81.840391|81.840391|0 [-0.47848, 0.41634]|
|Dev|slope|A|0.068871898|0.069921421|0.0010495 [0.00082474, 0.0012938]|
|Dev|slope|B|0.068724587|0.069495762|0.00077118 [0.00057315, 0.00097795]|
|Dev|slope|C|0.06837867|0.069066776|0.00068811 [0.00049147, 0.00088943]|
|Dev|MSE|A|3.1652597|3.1590515|-0.0062082 [-0.0077975, -0.0047686]|
|Dev|MSE|B|3.1661083|3.1617264|-0.0043819 [-0.0056949, -0.0030816]|
|Dev|MSE|C|3.1672786|3.1634981|-0.0037805 [-0.0050306, -0.0025251]|

![Training curves](curves.png)

[Resource use](resources.csv) includes full allocations for the three main runs per pilot. P28 smoke and aborted baseline checks consumed another 3,195 GPU seconds.
