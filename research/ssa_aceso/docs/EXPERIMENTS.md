# Experiment log: ACESO-sparse reproduction on Sherlock

Conventions: **Verified** = passed its stated criteria, with the job id. **Failed** = the cause is identified and the fix is
listed. **Pending** = submitted or waiting. "Independent" = our split (`aceso_mm10_folds_seed0.bed`); "exact" = needs
the authors' original `mm10_folds.bed`. Logs: `$SCRATCH/epione_work/logs/<job-name>.<jobid>.out`; outputs:
`$SCRATCH/epione_work/runs/`. Model code is the unmodified baseline (repo `8731a16`, branch `research/ssa-aceso`); the
trainer is the verbatim archived `train_aceso_decoder.py` (sha256 in `reference/SOURCE.sha256`).

| Date | Job | Experiment | Result | Notes |
|---|---|---|---|---|
| 12-13 | (dev 55751229) | env build, uv venv | Failed | CentOS 7 / glibc 2.17: numpy 2.4.6 and pysam 0.24.1 have no compatible wheels. Fixed by rebuilding the authors' conda+pip env (micromamba, archived `explicit.txt`) |
| 12-13 | (dev 55751229) | env build, conda+pip | **Verified** | python 3.11.17, torch 2.6.0+cu124; 110/110 pip pins identical to the archive |
| 12-13 | (dev) | T0: imports, data/asset checks, repo unit tests | **Verified** (fold check failed, see below) | 30 passed, 1 skipped; 43,123 cells, 9 samples with .tbi, checkpoint md5s match |
| 12-13 | (dev) | fold file | Failed (blocking for exact reproduction) | original `mm10_folds.bed` not in archive; Borzoi file is different; seed search unsuccessful (stopped). Independent split generated instead (`docs/fold_status.md`) |
| 12-13 | 55767012 | T1 GPU debug | Failed | `Ninja is required to load C++ extensions`. Fixed: jobs needing JIT load modules `ninja/1.13.1 gcc/12.4.0 cuda/12.4.0` |
| 12-13 | 55767536 | T1 GPU debug | **Verified** | L40S; bf16 matmul 265 TFLOP/s; JIT CUDA extension builds and runs; AlphaGenome + adapters built, 4,648,801 trainable params (= training log); published `step4000.pt` loads (156 tensors, 0 unexpected, 0 missing trainable); full-length forward 6.1 s, peak 9.9 GiB (8 cells); fwd+bwd 3.4 s, peak 18.8 GiB, all 156 trainable tensors receive finite grads |
| 12-13 | 55768638 | E1 published decoders on original fold 3 | Failed | `LocalEntryNotFoundError`: the trainer resolves AlphaGenome at revision `main`; the offline cache only had the pinned commit. Fixed: `fetch_assets.sh` records `refs/main` and asserts it equals the pinned `b01c0ffa…` |
| 12-13 | 55769162 | E2 pipeline training (independent split) | Failed | same cause as above; data loading itself passed (8,777 train windows read from the split) |
| 12-13 | 55770299 | E1 (resubmitted): stage-A best + published step4000 on original fold 3 | **Verified** (2 of 3 runs) | see E1 table below; the scratch-init control failed on a Bash bug (`init[@]: unbound variable`, empty array under `set -u` in bash 4.2), fixed with `${init[@]+...}`. The job aborted before its input-unchanged check, which is repeated in 55771262 |
| 12-13 | 55771262 | E1 scratch-init control only (`RUNS=scratch_init`) | **Verified** | val_pearson_log 0.0064 (floor); input files unchanged (size and mtime snapshot diff empty); the successful runs were not repeated |
| 12-13 | 55770300 | E2 pipeline training, independent split | **Phase A verified**; phase B failed (test design) | training / validation / checkpointing to step 80 verified (table below). Resume failed by design: `resume_schedule.py` raises `Changing a saved training budget requires --resume-restart-schedule` because phase B asked for `--max-steps 120` on a finished `--max-steps 80` run. This is a safety check in the authors' trainer, not a pipeline bug |
| 12-13 | 55774962 | E2b interruption + resume test (`--max-steps 60`, default warm-up 1,000) | Failed (test configuration) | phase A killed at step 40 as intended (losses at 20/40 identical to E2: deterministic data order). Resume raised `ValueError: (60, 1000)`: `resume_schedule.linear_schedule` requires warm-up < budget. Superseded by E2c |
| 12-13 | 55805076 / 55805077 / 55805082 | E2c minimal resume verification (`--max-steps 60 --warmup 20`; reference vs. killed-at-40-and-resumed; CPU comparison) | **Verified** | 14/14 checks pass with zero difference: losses, LRs (incl. mid-decay LR restored at the resume point), all 156 trainable tensors, Adam step counts and moments, scheduler state and schedule_config identical at step 60 (table below) |

## E1: published decoders on the original fold 3 (leakage-free, held-out)
Protocol: unmodified trainer, `eval_fold3.bed` (original fold 3 as the validation fold), lr = 0 (one no-op step),
32 windows sampled with `random_state=0`, 64 random nuclei per window (val seed 1), bf16, L40S. This is the same metric
code that produced the authors' logged validation values on fold 4.

| Checkpoint | val_pearson_log (fold 3, 32 win) | per_cell | spec_r | Authors' logged value (fold 4, 32 win) |
|---|---|---|---|---|
| stage-A best (`decoder_ag_scooby_ft160k_mixed.best.pt`, step 14,500) | **0.1561** | 0.1539 | 0.0568 | 0.1662 (per_cell 0.1652, spec_r 0.0619) |
| published ACESO-sparse (`…axesw_ft160k_mixed.step4000.pt`) | **0.1551** | 0.1530 | 0.0590 | checkpoint metadata "best" 0.1670 (axes fine-tune run) |
| scratch init (no checkpoint; job 55771262) | **0.0064** | 0.0064 | −0.0094 | – |

Interpretation and limits:
- This is an evaluation of the authors' checkpoints, not a reproduction. The windows differ (fold 3 vs fold 4), so the
  numbers are not expected to match exactly. Both checkpoints score 0.155–0.156 on fully held-out windows, about 6%
  below the authors' fold-4 value. Fold 4 also selected the stage-A checkpoint (selection bias), which is consistent
  with a slightly lower held-out score.
- The scratch-init floor (0.006) confirms that the 0.155 scores come from the trained adapters and read-out, not from the frozen trunk or the metric itself.
- 32 windows is a small sample. The variance across window samples has not been measured; scoring more windows (e.g. all
  1,473, about 25 min per checkpoint) would tighten the estimate.
- The axis fine-tune (step4000) was selected on a different criterion (within-type fold-change r), so a near-equal
  `val_pearson_log` is expected.

## E2: fresh-weight pipeline validation on the independent split (job 55770300, phase A)
Recipe: unmodified trainer, published defaults (accum 8, 64 nuclei/window, lr 2e-4, cell-state lr 4e-4, warm-up 1,000,
bf16, data seed 0), `aceso_mm10_folds_seed0.bed`, 8 val windows of our fold 4, 1× L40S.

| Step | loss (ours) | loss (authors' log; different train windows) | val_pearson_log (ours, 8 win) |
|---|---|---|---|
| 20 | 0.1319 | 0.1340 | |
| 40 | 0.1203 | 0.1199 | 0.0213 |
| 60 | 0.0919 | 0.0953 | |
| 80 | 0.0242 | 0.0424 | 0.0322 |

Verified: loss finite and decreasing, closely tracking the authors' early curve (an independent comparison: same recipe,
different windows); validation runs and rises (the authors' first logged value is 0.039 at step 250);
`last.pt`, `best.pt`, `step40.pt`, `step80.pt` and `DONE` written (renamed `DONE.phaseA` by the job script); GPU memory 18.9 GB; **21.9 s per optimizer step** on a
dedicated L40S (authors: 5.5–12.5 s on a shared 80 GB-class GPU).
Resume after interruption: verified separately in E2c (below). E2 phase B and E2b were test-design failures and are superseded.

## E2c: checkpoint resume verification (jobs 55805076 reference, 55805077 interrupted, 55805082 compare)
Configuration: identical arguments in both runs. Unmodified trainer, independent split, data seed 0,
`--max-steps 60 --warmup 20 --eval-every 20 --save-every 20 --val-seqs 2`, so LR peaks at step 20 and decays linearly to 0
at step 60. The interrupted run was killed by `timeout` (SIGTERM) after its step-40 checkpoint, then restarted with
`--auto-resume`. This short schedule only exercises the resume path; it is not a training recipe. Its very low
loss values come from reaching peak LR by step 20, unlike the published 1,000-step warm-up.

| Check (`smoke/compare_resume.py`) | Reference | Interrupted + resumed |
|---|---|---|
| resume point | – | killed after step 40 (`last.pt` step 40); resumed at step 40, epoch 0, position 320 |
| LR at resume (3 param groups) | – | 2.0e-4 / 1.0e-4 / 1.0e-4 (= schedule value at step 40) |
| logged LR at steps 20 / 40 / 60 | 4e-4 / 2e-4 / 0 | identical |
| logged loss at steps 20 / 40 / 60 | 0.00026 / 0.00048 / 0.00030 | identical |
| trainable weights at step 60 (156 tensors) | | ‖I − R‖ = 0 (relative to the step 40→60 update) |
| Adam state (step count 60, exp_avg, exp_avg_sq) | | identical (rel. diff 0) |
| scheduler last_epoch, param-group LRs, schedule_config | 60, [0, 0, 0] | identical |

The two `last.pt` files are distinct (different inodes, write times and bytes); the reference run never resumed.
Exact equality follows from the trainer restoring the model, optimizer, scheduler, sampler position and torch/CUDA
RNG states. Constraint to remember: a resume needs the same `--max-steps` and a warm-up shorter than the budget
(changing the budget requires `--resume-restart-schedule`).
