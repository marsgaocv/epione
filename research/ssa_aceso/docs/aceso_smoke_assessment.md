# Assessment: authors' `gse205117/aceso_smoke.py`

Question: does an end-to-end ACESO smoke test exist that does not depend on the original
`scooby_bench/mm10_folds.bed`? Answer: **not as written**. Details below; the script was read, not run.

## What it does (92 lines, "few steps per stage, not a result")
1. Stage 1: scGPT `StateEncoder` trained 30 steps against zero-shot EpiAgent states (`epiagent/zeroshot_mm0.5.h5ad`),
   panels sampled from the MERFISH depth distribution.
2. Stage 2: scooby decoder, `aceso.build_decoder(512)` with the **default backbone = Borzoi** (not AlphaGenome),
   4 optimizer steps on 40 training windows, validated on 2 windows.
3. Stage 3: joint encoder+decoder, 4 steps.
4. Inference on 1 held-out fold-3 window for 300 test-sample cells, plus a kNN-smoothed Pearson against observed
   insertions; peak aggregation.

The authors' log (`gse205117/aceso_smoke.log`) ends with `SMOKE OK`. Metrics are near zero as expected for 4+4 steps
(stage-2 val r 0.007, smoothed Pearson −0.019). It is a pipeline check, not a reproduction.

## Dependencies
| Dependency | Status here |
|---|---|
| `scooby_bench/mm10_folds.bed` (train: 40 windows outside fold3/4; val: 2 fold-4; test: 1 fold-3) | **missing**: original file not in archive |
| scGPT whole-human weights (`MD`) + scGPT source (`SCGPT_SRC`) | **missing** (not fetched; not needed for the decoder smoke tests) |
| Borzoi replicate-0 weights (HF `johahi/borzoi-replicate-0`) | not fetched (public) |
| MERFISH atlas `adata_merged.h5ad` (unpublished; per-cell depths only) | present under `$SCRATCH/epione/merfish_atlas` |
| `rna/gex_orth_counts.npz`, `rna/gex_orth_genes.tsv`, `epiagent/zeroshot_mm0.5.h5ad`, `peaks.tsv`, fragments | present |
| `scgpt` conda env | not built (only the `alphagenome` env exists) |

## Other blockers to running it as-is
- All paths are hard-coded to `/scratch/users/steorra/...`.
- It writes outputs to `{R}/aceso_smoke`, which is inside the original data tree. A run must redirect `OUT`.
- It exercises the Borzoi backbone, so it does not cover the AlphaGenome tower where SSA will go.

## Fold-free variant (proposal only; not implemented, pending decision)
The fold file is used only to pick 43 windows. A pipeline-only variant would:
- take the test window from `gse205117/merfish_eval/fold3_windows.tsv` (the original fold-3 windows, verified);
- take train/val windows also from that file's complement *only for training fresh weights*. No published
  checkpoint is evaluated, so the unverified split cannot inflate any reported number;
- use `backbone="alphagenome"`, redirect `OUT` to `$SCRATCH/epione_work/runs`, and add the scGPT weights/env.

Its value over T1 is that it exercises stages 1 and 3 (encoder, joint training). It needs the scGPT weights and a second env, so
it is not a quick win; recommended only if the encoder path is in scope for SSA.
