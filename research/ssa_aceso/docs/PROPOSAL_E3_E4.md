# Proposal: larger independent reproduction of the ACESO-sparse stage-A decoder (E3 → E4)

Status: proposal; nothing submitted. Precondition: E2 passes all checks (finite loss, decreasing loss, validation
runs, checkpoints written, resume continues).

## Goal
Train the unmodified ACESO-sparse stage-A decoder (`train_aceso_decoder.py --backbone alphagenome --decoder scooby`,
published defaults) from scratch on our independent split (`aceso_mm10_folds_seed0.bed`). Then compare it with the
authors' checkpoint on the **same held-out windows (original fold 3)** with the **same metric**. This is an independent
reproduction: the train/val windows differ from the authors'; the test windows, architecture, data and recipe are identical.

## Throughput (measured in E2, L40S, dedicated GPU)
- 21.9 s per optimizer step (accum 8 × 64 nuclei), GPU memory 18.9 GB.
- Authors: 5.5–12.5 s/step on an 80 GB-class GPU shared by three runs (MPS).
- Full published schedule: 40 epochs × ⌈8,777 / 8⌉ = 43,920 steps (authors: 43,760). That is ≈ 11 days on one L40S.
- The authors' selected checkpoint is at step 14,500, and their log ends at step 15,100. Their effective run was
  ~15k steps under the 40-epoch learning-rate schedule.

## Plan
Both stages use **one run directory** and the **full 40-epoch schedule**. We do not pass `--max-steps` below the full total,
so the learning-rate decay matches the authors' at every step. Stages are chained 2-day jobs with `--auto-resume`.
`last.pt` is written atomically at every evaluation, so a time-limit stop loses at most one eval interval.

| Stage | Steps | Est. GPU time (L40S) | Eval | Pass / compare |
|---|---|---|---|---|
| E3 | 0 → 4,000 | ≈ 25 h (1 job) | every 250 steps, 32 windows of our fold 4 | finite loss; val r rising like the authors' curve (theirs: 0.039 @ 250, 0.088 @ 500, …; full curve in `runs/ag_scooby_ft160k_mixed/train.log`). Compared qualitatively, since the val windows differ |
| E4 | 4,000 → ~15,000 | ≈ 67 h (2 chained jobs) | same | best-val checkpoint (selected on our fold 4, as the authors did on theirs) |
| E4-test | – | < 1 h | original fold 3 via `eval_fold3.bed` | our best checkpoint vs. the authors' stage-A best (0.1561 on the same 32 windows, E1), plus a larger window sample for both |

Command (E3; E4 is the same job resubmitted, `--auto-resume` continues):
```bash
cd research/ssa_aceso/slurm
sbatch --export=ALL,SITE=$SCRATCH/epione_work/site_indep_seed0,RUN=indep_seed0_stageA \
       --time=1-04:00:00 train.sbatch --data-seed 0 --eval-every 250 --val-seqs 32 --save-every 1000
```
(`train.sbatch` takes `SITE` through `common.sh` and requests `-G 1 -C "GPU_SKU:L40S|GPU_SKU:H100_SXM5"`. A dependent
chain is used for E4: `--dependency=afterany:<E3 job>`.)

## Cost and options
- E3 ≈ 1 GPU-day, E4 ≈ 3 more GPU-days on L40S: about 4 GPU-days in total.
- H100 nodes (3 on `gpu`, 1 on `hns`) are probably 2–3× faster per step, but they are scarce. L40S (8 + 2 nodes) is the realistic default.
- A cheaper alternative is to stop after E3 (4,000 steps) and compare val curves only. That gives no test-fold comparison at
  matched training length.

## Limitations to state in the report
- Different train/val windows from the authors': loss and val curves are comparable only qualitatively. The fold-3
  test comparison is like-for-like.
- One seed (data seed 0). The authors also report one run for this stage.
- The axis-contrast fine-tune (published `step4000`) is a later stage. Its inputs (`axes_gse205117.tsv`) and launcher
  were not yet under `project/` when the archive was assembled; scope it after E4.
- Exact reproduction (authors' val r 0.1662 on their fold 4; matching loss trajectory step by step) still needs the original BED.
