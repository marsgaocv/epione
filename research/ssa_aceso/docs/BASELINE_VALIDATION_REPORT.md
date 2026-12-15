# ACESO-sparse baseline validation on Sherlock: final report

Date: 2026-12-13. Branch `research/ssa-aceso`, model code at baseline commit `8731a16` (unmodified).
Scope: show that the **original, unmodified** ACESO-sparse (mouse, GSE205117) pipeline builds, trains, evaluates,
checkpoints and resumes on Sherlock, and that it gives numbers comparable to the authors'. No SSA code, no architecture
change. Per-job details: `EXPERIMENTS.md`. Fold details: `fold_status.md`.

**Conclusion: baseline verification is complete.** Every infrastructure and pipeline check passed. Exact reproduction of
the authors' fold-4 numbers is the one item still blocked, by the missing original fold BED; it is listed under the
limitations below.

## 1. Configuration

| Item | Value |
|---|---|
| Hardware | 1× NVIDIA L40S 48 GB (`gpu` partition), Slurm batch jobs only |
| OS constraint | CentOS 7 / glibc 2.17, so the env is conda + pip, not pure pip (see README "Deviations") |
| Environment | `$GROUP_HOME/marsgao/envs/aceso`: Python 3.11.17, torch 2.6.0+cu124, triton 3.2.0, alphagenome-pytorch 0.3.1 (no-deps). Built by `env/build_env.sh` from the archived conda spec (`env/explicit.conda.txt`) plus 110 pip pins (`env/requirements.pip.txt`), all 110 matching the archive. Realised freeze: `env/freeze.realized.txt` |
| JIT toolchain | modules `devel ninja/1.13.1 gcc/12.4.0 cuda/12.4.0` (`NEED_NVCC=1` in `slurm/common.sh`) |
| Trainer | verbatim `gse205117/scooby/train_aceso_decoder.py` (sha256 `5839b4b5…`) and `resume_schedule.py` (`53d7e769…`), copies in `reference/` |
| Model | AlphaGenome trunk (frozen) + LoRA r8 (`q_proj`, `v_proj`, `mlp.fc1`, `mlp.fc2`) + LoCon + scooby hypernetwork read-out; 4,648,801 trainable params |
| External assets (`assets/ASSETS.sha256`) | AlphaGenome `gtca/alphagenome_pytorch@b01c0ffa…` (`8c1cde57…`; HF `refs/main` asserted equal to it), UCSC mm10 (`db16cb46…`), scooby `dbfe6cd` |
| Recipe (E2) | published defaults: accum 8, 64 nuclei/window, lr 2e-4, cell-state lr 4e-4, warm-up 1,000, bf16, data seed 0 |
| Data | `$SCRATCH/epione` was only read. The input size and mtime snapshot was unchanged after E1 (job 55771262) |

### Fold split (independent)
The authors' `scooby_bench/mm10_folds.bed` is not in the archive and cannot be recovered (Borzoi's mouse BED is a different
file; a seed search did not match). We generated our own split with `folds/make_folds.py`:
- The `make_fold_bed` grid: 11,695 windows of 196,608 bp in 846 contiguous 16-window blocks.
- The **original test fold 3 is preserved exactly**: 1,473 windows = 106 whole blocks, recovered from `merfish_eval/fold3_windows.tsv`.
- The other 740 blocks are permuted with `numpy.random.default_rng(0)` and dealt round-robin to folds 0–2 and 4–7.
- Result: train 8,777 (original 8,749), val (fold 4) 1,445, test (fold 3) 1,473. Splits are block-disjoint (asserted), so there is no window overlap.
- Checksums (`folds/FOLDS.sha256.txt`): `aceso_mm10_folds_seed0.bed` `b325ebc8…`, `eval_fold3.bed` `79c4a469…`.

## 2. Results

| ID | Job(s) | What | Status | Key numbers |
|---|---|---|---|---|
| T0 | dev | imports, data/asset metadata, repo unit tests | **Verified** | 30 passed, 1 skipped; 43,123 cells × 512-d states; checkpoint md5s match |
| T1 | 55767536 | GPU, bf16, JIT CUDA build, trunk + published checkpoint, fwd/bwd at 524,288 bp | **Verified** | 265 TFLOP/s bf16; `step4000.pt` loads (156 tensors, 0 unexpected); fwd 6.1 s / 9.9 GiB; fwd+bwd 3.4 s / 18.8 GiB; all grads finite |
| E1 | 55770299, 55771262 | published decoders on the held-out **original fold 3** (32 windows, lr 0) | **Verified** | stage-A best **0.1561**, published step4000 **0.1551**, scratch init 0.0064 (val_pearson_log). Authors' fold-4 value: 0.1662 |
| E2 | 55770300 (phase A) | fresh training, 80 steps, independent split | **Verified** | loss 0.1319 / 0.1203 / 0.0919 / 0.0242 at steps 20/40/60/80 (authors 0.1340 / 0.1199 / 0.0953 / 0.0424); val r 0.021 → 0.032; checkpoints written; 21.9 s/step, 18.9 GB |
| E2c | 55805076, 55805077, 55805082 | kill at step 40, `--auto-resume` to 60, compare with an uninterrupted run | **Verified** | 14/14 checks with zero difference: losses, LR schedule (resumed mid-decay at the correct LR), all 156 weights, Adam step and moments, scheduler state |

Failed attempts were all fixed or superseded. Each is listed with its cause in `EXPERIMENTS.md`:
- uv-only env (glibc);
- T1 without ninja;
- HF `refs/main` missing offline;
- a Bash empty-array bug;
- E2 phase B: the budget changed on resume, which the trainer's safety check correctly refuses;
- E2b: warm-up ≥ budget.

None was a defect in the ACESO code.

### Interpretation
- **Evaluation:** the authors' checkpoints reach 0.155–0.156 on fully held-out fold-3 windows. That is about 6% below their fold-4
  number, which is consistent with selection on fold 4 and a different, small (32-window) sample. The scratch floor (0.006) shows
  the score comes from the trained adapters.
- **Training:** with the published recipe, early loss tracks the authors' curve within a few percent through step 60. The windows
  differ, so this is an independent comparison, not an exact one.
- **Resume:** interruption and resumption are exact. This requires the same `--max-steps` and a warm-up shorter than the
  budget. Changing the budget needs `--resume-restart-schedule`.

## 3. Reproduction limitations
1. **Independent, not exact.** The original fold BED is missing. Train and val windows differ from the authors', so loss and
   val curves are only qualitatively comparable. Test fold 3 is identical, so test-set comparisons are like-for-like.
   The exact tiers T2 (val r 0.1662 on the authors' 32 fold-4 windows) and T3 (exact loss trajectory) wait for the original
   file (`slurm/smoke_eval.sbatch`, `smoke_train.sbatch`; the collaborator has been asked).
2. **E1 uses 32 windows.** Variance across window samples has not been measured. All 1,473 fold-3 windows take about 25 min per
   checkpoint.
3. **No full retraining.** E2 ran 80 steps; E2c is a 60-step test schedule (warm-up 20) whose loss values are not
   meaningful as training results. Matched-length training (about 15k steps) is proposed in `PROPOSAL_E3_E4.md` (about 4 L40S
   GPU-days) and has not been run. At 21.9 s/step, the full 43,920-step schedule would take about 11 days on one L40S.
4. **Throughput.** 21.9 s/step on a dedicated L40S vs. 5.5–12.5 s/step reported by the authors on an 80 GB-class GPU. The gap is
   not investigated; H100 nodes are scarce.
5. **Paper Figure 3 metrics not reproduced.** They need the scGPT source/vocab and the fig3 scripts (to scope).
6. **Axis-contrast fine-tune (published `step4000`)** was evaluated but not retrained; its inputs were not in the archive.
7. **Environment deviations:** alphagenome-pytorch is installed ignoring its Python ≥ 3.12 metadata (as in the authors' working env),
   and flash_attn is dropped (it is not on the decoder path).

## 4. Preserved records
- Job logs: `$SCRATCH/epione_work/logs/*.out` (all jobs, including the failed ones).
- Runs: `$SCRATCH/epione_work/runs/`:
  - E1 results JSON and train logs;
  - E2 phase-A checkpoints (`step40/80`, `best`, `last`);
  - E2c reference and interrupted runs.
- Checksums in the repo: `assets/ASSETS.sha256`, `folds/FOLDS.sha256.txt`, `reference/SOURCE.sha256`, `env/freeze.realized.txt`.
- `$SCRATCH` is purged on inactivity; anything needed long term must be copied to `$GROUP_HOME` or Oak.

## 5. Next phase
SSA integration analysis, with no implementation yet. Starting points:
- `docs/ssa_integration_survey.md`: architecture, attention modules, sequence resolution and analytic FLOPs. Its measured section is still empty.
- `smoke/profile_trunk.py` / `slurm/profile_trunk.sbatch`: written, not yet run.
