# ssa_aceso: reproducible ACESO baseline on Sherlock (pre-SSA)

Infrastructure for integrating SSA (Simplified Sparse Attention, arXiv 2604.20920,
github.com/yuzhenmao/simplified-sparse-attention) into ACESO. This directory holds no model changes yet. It
pins an environment, provides Slurm scripts, and runs a tiered smoke test showing that the **unmodified**
ACESO-sparse pipeline runs on Sherlock and reproduces recorded numbers.

**Status (2026-12-13): baseline verification complete.** See `docs/BASELINE_VALIDATION_REPORT.md`.

The original archive and data in `$SCRATCH/epione` are only read, never written. All outputs go to
`$SCRATCH/epione_work/{runs,logs}`. Sherlock rules: `/etc/agents/AGENTS.md`.

## Layout
| Path | What |
|---|---|
| `env/paths.sh` | all locations, defined once (env in `$GROUP_HOME`, caches in `$SCRATCH/.cache`) |
| `env/explicit.conda.txt` | conda layer, a verbatim copy of the archived `env_specs/alphagenome/explicit.txt` (URLs + md5) |
| `env/requirements.pip.txt` | pip layer: the archived `pip.txt`, minus conda-owned entries, flash_attn and jupyter |
| `env/requirements.nodeps.txt` | `alphagenome-pytorch==0.3.1`, hash-pinned (see "Deviations") |
| `env/reference_alphagenome_pip.txt` | the archived `pip.txt`, verbatim, for diffing |
| `env/build_env.sh` | builds `$GROUP_HOME/marsgao/envs/aceso` (micromamba + uv) |
| `assets/fetch_assets.sh` | AlphaGenome weights (HF, pinned revision), mm10, fold BED, scooby@dbfe6cd → `ASSETS.sha256` |
| `site/make_site.sh` | `$EPIONE_ROOT` overlay of symlinks, so the archived scripts run unmodified |
| `reference/` | verbatim copies of `gse205117/scooby/train_aceso_decoder.py` and `resume_schedule.py` (+ sha256) |
| `smoke/` | `env_check.py`, `data_check.py`, `trunk_forward.py`, `data_snapshot.sh`, `compare_resume.py`; `profile_trunk.py` (SSA phase, not yet run) |
| `folds/` | `make_folds.py` (independent split + fold-3 eval BED) and `FOLDS.sha256.txt` |
| `docs/` | **`BASELINE_VALIDATION_REPORT.md`** (start here), `EXPERIMENTS.md` (job log), `fold_status.md`, `PROPOSAL_E3_E4.md`, `ssa_integration_survey.md` (draft) |
| `slurm/` | `common.sh` + `setup_env`, `fetch_assets`, `gpu_debug` (T1), `e1_eval_fold3`, `e2_pipeline_train`, `e2c_resume` / `e2c_compare`; `smoke_eval` / `smoke_train` (exact T2/T3, wait for the original BED); `train` / `eval` templates; `profile_trunk` (SSA phase) |

## Run
Submit from `research/ssa_aceso/slurm` (logs go to `$SCRATCH/epione_work/logs`):
```bash
cd research/ssa_aceso/slurm
a=$(sbatch --parsable setup_env.sbatch)
b=$(sbatch --parsable --dependency=afterok:$a fetch_assets.sbatch)       # + site overlay + T0 data check
c=$(sbatch --parsable --dependency=afterok:$b gpu_debug.sbatch)          # T1
d=$(sbatch --parsable --dependency=afterok:$c smoke_eval.sbatch)         # T2
sbatch --dependency=afterok:$d smoke_train.sbatch                        # T3
```
T0 (CPU) can run in any allocation:
```bash
source env/paths.sh; export PATH=$ACESO_ENV/bin:$PATH EPIONE_ROOT=$ACESO_SITE
python smoke/env_check.py --cpu && python smoke/data_check.py && python -m pytest -q tests/test_aceso.py tests/test_aceso_training.py
```

## Smoke-test tiers and pass criteria
| Tier | What | Pass |
|---|---|---|
| T0 | imports and versions; inputs present; shapes/counts (43,123 cells × 512-d states, 9 samples with .tbi, folds: 8,749 train windows of 196,608 bp); checkpoint md5s; repo unit tests | all PASS |
| T1 | CUDA, bf16, JIT CUDA extension (the SSA kernel build path); AlphaGenome + LoRA/LoCon + published `step4000.pt`; one forward and one backward at 524,288 bp | `[1, 6144, n]`, finite; checkpoint keys match |
| T2 | reference trainer, `--init-from` the stage-A best checkpoint, lr 0, then validation on the same 32 fold-4 windows | `val_pearson_log` = 0.1662 ± 0.01 (recorded value, step 14,500) |
| T3 | reference trainer from scratch with published defaults: 40 steps, then `--auto-resume` to 60 | loss at steps 20 and 40 within 10% of the recorded 0.1340 / 0.1199; resume works; s/step and GPU GB logged |

T2 and T3 snapshot the size and mtime of every input file before and after the run; the diff must be empty.

## Deviations from the archived setup (and why)
- **Conda + pip, not pure pip.** Sherlock nodes run CentOS 7 (glibc 2.17). Several pinned wheels (numpy 2.4.6,
  pysam 0.24.1, ...) need glibc ≥ 2.28, so the archived env layered pip on conda-forge. We rebuild it the same way
  from the archived explicit spec. Micromamba is not a Sherlock module; the official static binary is
  downloaded with sha256 verification into `$GROUP_HOME/marsgao/bin`.
- **alphagenome-pytorch 0.3.1 is installed with `--no-deps --ignore-requires-python`.** Its metadata says Python ≥ 3.12, but the
  archived working env ran it on 3.11.17. The 3.12 env is archived as `alphagenome_py312_broken`. Its runtime
  dependencies (numpy, safetensors, torch) are pinned in the other layers.
- **flash_attn is dropped.** It is only used by the Flashzoi backbone and EpiAgent, neither of which is in the decoder path.
- **Fold BED: original missing; independent split in use.** The authors' `scooby_bench/mm10_folds.bed` is not in the
  archive and not public. We generated `aceso_mm10_folds_seed0.bed` (`folds/make_folds.py`). It uses the `make_fold_bed` grid,
  pins the original fold 3 (recovered exactly from `merfish_eval/fold3_windows.tsv`), and assigns the other blocks with seed 0.
  Results on it are an **independent** reproduction, not an exact one. See `docs/fold_status.md` for the split, the leakage
  argument, the usage rules, and which experiments still need the original file.
- **The reference trainer runs our branch's `epione.models.aceso`** (the site overlay maps `epione_dev/wt/aceso` → this
  repo). That is intended: SSA changes made here are exercised by the same trainer.

## Notes for the SSA phase
- The attention to replace or augment lives in AlphaGenome's tower: `AlphaGenomeScooby.lower` and `upper` iterate
  `ag.tower.blocks` via `ag.tower._forward_block` (`epione/models/aceso/_alphagenome.py`). There are about 4,096 tokens at 128 bp,
  the attention is bidirectional with a pair-activation bias, and LoRA sits on `q_proj` / `v_proj`.
- SSA targets causal LLM decoding with gist tokens, so the adaptation needs design work: it is not a kernel swap.
- SSA's CUDA kernels are JIT-built (`torch.utils.cpp_extension`). Jobs set `NEED_NVCC=1` (loads `cuda/12.4.0`,
  `TORCH_CUDA_ARCH_LIST=8.9;9.0` for L40S/H100). SSA pins triton 3.2.0, the same version torch 2.6 uses.
- `slurm/train.sbatch` and `eval.sbatch` take `TRAINER=<modified script>`, so SSA variants run under the same harness.
