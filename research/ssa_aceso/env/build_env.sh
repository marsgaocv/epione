#!/usr/bin/env bash
# Build the isolated ACESO environment = the authors' archived `alphagenome` env, rebuilt:
#   1. conda layer: explicit.conda.txt (exact conda-forge/bioconda URLs + md5; python 3.11.17, numpy, pysam, ...)
#      conda-forge builds target glibc 2.17, which is what Sherlock (CentOS 7) has; pip wheels of several
#      pinned packages need glibc >= 2.28, which is why the authors' env was conda + pip too.
#   2. pip layer:   requirements.pip.txt (archived pip pins; torch 2.6.0+cu124), installed with uv
#   3. requirements.nodeps.txt (alphagenome-pytorch, see that file) and the working repo, editable, --no-deps
# Idempotent: an existing env is reused (pass --fresh to rebuild layer 1 into a new prefix by hand).
# Run inside a Slurm job (slurm/setup_env.sbatch) or an sh_dev session, never on a login node.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
source "$HERE/paths.sh"
module purge
module load devel uv/0.10.8
mkdir -p "$ACESO_TOOLS" "$MAMBA_ROOT_PREFIX" "$CONDA_PKGS_DIRS" "$UV_CACHE_DIR" "$(dirname "$ACESO_ENV")"

MM="$ACESO_TOOLS/micromamba-$MICROMAMBA_VERSION"
if [[ ! -x "$MM" ]]; then                      # official static binary, sha256-verified (no install script)
    U="https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64"
    curl -fsSL "$U" -o "$MM.tmp"
    echo "$(curl -fsSL "$U.sha256" | cut -d' ' -f1)  $MM.tmp" | sha256sum -c -
    chmod +x "$MM.tmp" && mv "$MM.tmp" "$MM"
fi

if [[ ! -x "$ACESO_ENV/bin/python" ]]; then
    "$MM" create -y --prefix "$ACESO_ENV" --file "$HERE/explicit.conda.txt"
fi
PY="$ACESO_ENV/bin/python"

uv pip install --python "$PY" --torch-backend cu124 -r "$HERE/requirements.pip.txt"
"$PY" -m pip install --no-deps --ignore-requires-python --require-hashes --no-cache-dir -r "$HERE/requirements.nodeps.txt"
uv pip install --python "$PY" --no-deps -e "$REPO"

uv pip freeze --python "$PY" > "$HERE/freeze.last.txt"
"$MM" env export --prefix "$ACESO_ENV" --explicit --md5 > "$HERE/explicit.last.txt" 2>/dev/null || true
# realized env vs archived pins (versions only)
"$PY" - "$HERE/reference_alphagenome_pip.txt" "$HERE/freeze.last.txt" <<'PY'
import re, sys
def pins(p):
    d = {}
    for l in open(p):
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", l.strip())
        if m: d[m.group(1).lower().replace("_", "-")] = m.group(2)
    return d
ref, got = pins(sys.argv[1]), pins(sys.argv[2])
diff = {k: (v, got.get(k)) for k, v in ref.items() if k in got and got[k].split("+")[0] != v.split("+")[0]}
print(f"pip pins compared: {len(set(ref) & set(got))}; differing from archive: {diff or 'none'}")
PY
"$PY" -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "env ready: $ACESO_ENV"
