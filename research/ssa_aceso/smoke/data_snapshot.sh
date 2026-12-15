#!/usr/bin/env bash
# Record size + mtime (+ path) of every input the smoke tests read from the original data tree, so a
# before/after diff proves the data was not modified. Metadata only.
#   data_snapshot.sh <out.tsv>            # write snapshot
#   diff before.tsv after.tsv             # must be empty
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../env/paths.sh"
D="$ACESO_DATA"
{
  find "$D/gse205117/data" -maxdepth 1 -type f -name '*ATAC_fragments.tsv.gz*'
  echo "$D/gse205117/rna/cells.tsv.gz"
  echo "$D/gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet"
  find "$D/models/weights/aceso_sparse" -maxdepth 1 -type f
} | sort | xargs stat -c '%s	%Y	%n' > "$1"
echo "snapshot: $(wc -l < "$1") files -> $1"
