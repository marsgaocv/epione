#!/usr/bin/env bash
# Fetch the public third-party assets that the archive does not ship, into $ACESO_EXTERNAL.
# Idempotent: skips anything already present. Writes checksums to assets/ASSETS.sha256 (kept in the repo).
# Run inside a Slurm job (slurm/fetch_assets.sbatch). Needs outbound network.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env/paths.sh"
PY="$ACESO_ENV/bin/python"
X="$ACESO_EXTERNAL"; mkdir -p "$X"/{genome/mm10,scooby_bench,hf}

# 1. AlphaGenome PyTorch port (Google DeepMind AlphaGenome Model Terms: non-commercial, not redistributable)
"$PY" - <<EOF
from huggingface_hub import hf_hub_download
p = hf_hub_download("$AG_REPO", "model_all_folds.safetensors", revision="$AG_REVISION")
print("alphagenome weights:", p)
# The decoder code calls hf_hub_download(repo, file) WITHOUT a revision (= "main"); offline jobs need refs/main in
# the cache. Resolve it once online and require that it is the pinned revision.
q = hf_hub_download("$AG_REPO", "model_all_folds.safetensors")
import os
ref = open(os.path.join(os.environ["HF_HOME"], "hub", "models--" + "$AG_REPO".replace("/", "--"), "refs", "main")).read().strip()
assert ref == "$AG_REVISION", f"HF main ({ref}) != pinned revision $AG_REVISION: pin explicitly before training"
print("refs/main ->", ref, "(= pinned revision)")
EOF

# 2. mm10 genome (UCSC)
if [[ ! -s "$X/genome/mm10/mm10.fa" ]]; then
    curl -fsSL https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.fa.gz -o "$X/genome/mm10/mm10.fa.gz"
    gunzip -f "$X/genome/mm10/mm10.fa.gz"
fi
[[ -s "$X/genome/mm10/mm10.fa.fai" ]] || "$PY" -c "import pysam,sys; pysam.faidx(sys.argv[1])" "$X/genome/mm10/mm10.fa"

# 3. fold file: NOT recoverable from public sources. The training folds (scooby_bench/mm10_folds.bed: contiguous
#    blocks of 16 x 196,608-bp windows, edge windows dropped, 8 folds; 8,749 train windows) are not in the archive.
#    Borzoi's sequences_mouse.bed is a different (overlapping, 49,369-window) file, and epione's make_fold_bed
#    reproduces the window grid but not the block-to-fold assignment (verified against
#    gse205117/merfish_eval/fold3_windows.tsv). Obtain the original file from the authors and place it at
#    $X/scooby_bench/mm10_folds.bed; data_check.py verifies the counts.
[[ -s "$X/scooby_bench/mm10_folds.bed" ]] || echo "WARNING: $X/scooby_bench/mm10_folds.bed missing (see comment above)"

# 4. scooby source at the commit the decoder scripts import
if [[ ! -d "$X/scooby-dbfe6cd/.git" ]]; then
    git clone -q https://github.com/gagneurlab/scooby.git "$X/scooby-dbfe6cd"
fi
(cd "$X/scooby-dbfe6cd" && git checkout -q dbfe6cd150d018d46a6d24ffa0406d7f2e89b471)
echo "scooby at $( (cd "$X/scooby-dbfe6cd" && git rev-parse HEAD))"

# checksums (fast files only; the 2.7 GB FASTA and the weights are hashed too, once)
AGW=$("$PY" -c "from huggingface_hub import hf_hub_download as h; print(h('$AG_REPO','model_all_folds.safetensors',revision='$AG_REVISION',local_files_only=True))")
{
  echo "# generated $(date -Iseconds) on $(hostname) by fetch_assets.sh"
  sha256sum "$AGW" | sed "s#  .*#  hf:$AG_REPO@$AG_REVISION/model_all_folds.safetensors#"
  (cd "$X" && sha256sum genome/mm10/mm10.fa; [[ -s scooby_bench/mm10_folds.bed ]] && sha256sum scooby_bench/mm10_folds.bed || true)
  echo "git  scooby-dbfe6cd $( (cd "$X/scooby-dbfe6cd" && git rev-parse HEAD))"
} > "$HERE/ASSETS.sha256"
cat "$HERE/ASSETS.sha256"
