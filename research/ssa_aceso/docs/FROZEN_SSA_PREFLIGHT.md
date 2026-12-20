# Frozen mouse ACESO × SSA pilot

The uploaded mouse BED passed the available split checks. No GPU work has started.

## Checkpoint verification

CPU inspection of `$ACESO_WEIGHTS/aceso_sparse/decoder_ag_scooby_ft160k_mixed.best.pt` found 148 nonzero AlphaGenome adapter tensors and eight nonzero cell_state_to_conv tensors. All 156 optimizer states recorded step 14,500. The archived `gse205117/scooby/runs/ag_scooby_ft160k_mixed/train.log` matches the stored best score. The published axesw step4000 fine-tune also contains both tensor groups. The independent E2 runs were short pipeline checks.

## Pipeline

`reference/train_aceso_decoder.py` uses Poisson–multinomial loss with total_weight 0.2. In `epione/models/aceso/_alphagenome.py`, forward_seq_to_emb returns [1, 1536, 6144] over the central 196,608 bp of a 524,288 bp input. The 512-dimensional RNA states from `gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet` drive forward_cell_embs_only. The existing forward_convs_on_emb produces [1, 6144, cells].

Historical stage-A validation on 32 original fold 4 windows at step 14,500 gave val_pearson_log 0.166154, val_pearson_per_cell 0.165157 and val_spec_r 0.061901. The trainer does not report PB1 or PB2. These are historical metrics only.

## Split check

The uploaded `mm10_folds.bed` has SHA-256 `36846599d6b84fdc33db0de90a47c09e8367bd1035a6dd596839bd800d48e80e`. All 11,693 windows are unique and 196,608 bp long. Training folds 0–2 and 5–7 total 8,749 windows, matching the stage-A log. Fold 4 has 1,471 windows including both archived calibration blocks. Fold 3 matches the archived 1,473 coordinates in order. Only coordinate metadata was compared. No test examples were loaded. The minimum cross-fold gap of 393,216 bp exceeds both input flanks combined (327,680 bp).

The seed-0 reconstruction includes two additional windows on chr5_JH584299_random and different fold assignments. Exclude it and all residual overlays.

## Implementation plan

1. Fix one seed, 256 training windows, 64 validation windows and validation cells. Cache only their frozen DNA features at fixed coordinates and orientation.
2. Freeze the step-14,500 model in evaluation mode. Use existing RNA states. Pool one learned gist per 64 tokens, form DNA and cell-conditioned queries per 64-token block and retrieve four chunks using four heads and 64 hidden dimensions. Combine differentiable gist attention with original-token attention. Project the block update and apply the zero-initialized scalar gate. Apply the frozen linear readout to the block update before broadcasting its logit contribution, adding bias once and applying softplus last.
3. Smoke-test prediction and loss parity, shapes, gradient flow before and after the first gate update, and frozen weights. Measure memory and time. Include extraction and evaluation in the eight GPU-hour limit.
4. Compare frozen ACESO with the adapter only. Use AdamW at 1e-4 for at most 1,000 steps. Evaluate at 0, 100, 250, 500 and 1,000 on identical samples. Record losses, correlations, paired changes, gate, cross-cell top-four overlap, parameter count and resource usage. Stop after this pilot.
