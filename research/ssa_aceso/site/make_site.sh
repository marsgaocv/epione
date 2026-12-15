#!/usr/bin/env bash
# Build the EPIONE_ROOT overlay that the archived training scripts expect, from symlinks only.
# Nothing is copied from or written into the original data tree ($ACESO_DATA).
#   $ACESO_SITE/gse205117                 -> $ACESO_DATA/gse205117     (read-only use)
#   $ACESO_SITE/epione_dev/wt/aceso       -> working repo (scripts import OUR branch's epione.models.aceso)
#   $ACESO_SITE/external/scooby-dbfe6cd   -> fetched scooby source
#   $ACESO_SITE/scooby_bench/mm10_folds.bed, genome/mm10/mm10.fa(.fai) -> fetched assets
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env/paths.sh"
# Usage: make_site.sh [SITE_DIR] [FOLDS_BED]
#   default: SITE_DIR=$ACESO_SITE, FOLDS_BED=$ACESO_EXTERNAL/scooby_bench/mm10_folds.bed (the ORIGINAL file, once
#   obtained). Per-experiment overlays (e.g. $ACESO_WORK/site_eval_fold3 with folds/eval_fold3.bed) differ only in
#   the fold BED.
S="${1:-$ACESO_SITE}"; X="$ACESO_EXTERNAL"; FOLDS="${2:-$X/scooby_bench/mm10_folds.bed}"
mkdir -p "$S"/{epione_dev/wt,external,scooby_bench,genome/mm10}
ln -sfn "$ACESO_DATA/gse205117"            "$S/gse205117"
ln -sfn "$ACESO_REPO"                      "$S/epione_dev/wt/aceso"
ln -sfn "$X/scooby-dbfe6cd"                "$S/external/scooby-dbfe6cd"
ln -sfn "$FOLDS"                           "$S/scooby_bench/mm10_folds.bed"
ln -sfn "$X/genome/mm10/mm10.fa"           "$S/genome/mm10/mm10.fa"
ln -sfn "$X/genome/mm10/mm10.fa.fai"       "$S/genome/mm10/mm10.fa.fai"
missing=0
for p in gse205117/rna/cells.tsv.gz epione_dev/wt/aceso/epione/models/aceso/__init__.py \
         external/scooby-dbfe6cd/scooby scooby_bench/mm10_folds.bed genome/mm10/mm10.fa genome/mm10/mm10.fa.fai; do
    if [[ -e "$S/$p" ]]; then echo "ok      $p"; else echo "MISSING $p"; missing=1; fi
done
exit $missing
