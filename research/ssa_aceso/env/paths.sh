# Single source of truth for locations (sourced by build_env.sh, slurm/common.sh, site/, assets/).
# Filesystems are referenced through their Sherlock environment variables.
export ACESO_TOOLS="$GROUP_HOME/marsgao/bin"                  # micromamba binary (not purged)
export MAMBA_ROOT_PREFIX="$GROUP_HOME/marsgao/micromamba"     # micromamba state (not purged)
export ACESO_ENV="$GROUP_HOME/marsgao/envs/aceso"            # the conda env (not purged)
export MICROMAMBA_VERSION=2.10.0-0
export CONDA_PKGS_DIRS="$SCRATCH/.cache/conda-pkgs"         # package cache: disposable
export UV_LINK_MODE=copy

# disposable caches on SCRATCH (never in $HOME, which is nearly full)
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
export PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export XDG_CACHE_HOME="$SCRATCH/.cache/xdg"
export HF_HOME="$SCRATCH/.cache/hf"
export TORCH_EXTENSIONS_DIR="$SCRATCH/.cache/torch_extensions"

# research workspace
export ACESO_DATA="$SCRATCH/epione"                          # original archive + data: READ ONLY
export ACESO_WORK="$SCRATCH/epione_work"
export ACESO_REPO="$ACESO_WORK/epione"
export ACESO_EXTERNAL="$ACESO_WORK/external"                 # fetched public assets
export ACESO_SITE="$ACESO_WORK/site"                         # symlink overlay used as EPIONE_ROOT
export ACESO_RUNS="$ACESO_WORK/runs"
export ACESO_LOGS="$ACESO_WORK/logs"
export ACESO_WEIGHTS="$ACESO_DATA/models/weights"
export AG_REPO=gtca/alphagenome_pytorch
export AG_REVISION=b01c0ffa73e07c053491f3b5ea8bcf67d93b9920   # = revision recorded in the training doc
