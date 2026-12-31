#!/bin/bash
# Builds the EPIONE_ROOT overlay for the residual-baseline experiment (idempotent).
# Read-only inputs are symlinked from the baseline site ($ACESO_SITE -> $SCRATCH/epione, never modified);
# the Fig 3 benchmark tree is a real, writable directory filled from the paper archive (aggregate inputs only).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../ssa_aceso/env/paths.sh"
SITE="$ACESO_WORK/site_resid"
TAR="$ACESO_DATA/reproduction_archive/epione_paper_project_fig3_fig6.tar"
mkdir -p "$SITE/paper/fig3/results/t0" "$SITE/paper/fig3/results/t1"
for d in epione_dev external genome gse205117 scooby_bench; do
    [[ -e "$SITE/$d" ]] || ln -s "$ACESO_SITE/$d" "$SITE/$d"
done
ln -sfn "$HERE/reference" "$SITE/paper/fig3/scripts"          # the author's scripts, verbatim (reference/SOURCE.sha256)
if [[ ! -f "$SITE/paper/fig3/results/t1/obs_gse280587.npz" ]]; then
    tmp="$(mktemp -d "$ACESO_WORK/.extract.XXXX")"
    tar -xf "$TAR" -C "$tmp" \
        ./project/paper/fig3/results/t1/windows.tsv \
        ./project/paper/fig3/results/t1/cells_gse280587.tsv \
        ./project/paper/fig3/results/t1/obs_gse280587.npz \
        ./project/paper/fig3/results/t1/pred_ag32_scooby_axesw_s4000_gpu \
        ./project/paper/fig3/results/t0/gse280587_peaks.bed
    cp -rn "$tmp/project/paper/fig3/results/t1/." "$SITE/paper/fig3/results/t1/"
    cp -n "$tmp/project/paper/fig3/results/t0/gse280587_peaks.bed" "$SITE/paper/fig3/results/t0/"
    rm -rf "$tmp"
fi
if [[ ! -f "$SITE/paper/fig3/results/t0/gse280587_thinned_r0.npy" ]]; then   # R1 tier-b predictions: cohort states
    tmp="$(mktemp -d "$ACESO_WORK/.extract.XXXX")"
    tar -xf "$TAR" -C "$tmp" ./project/paper/fig3/results/t0/gse280587_cells.tsv ./project/paper/fig3/results/t0/gse280587_thinned_r0.npy
    cp -n "$tmp/project/paper/fig3/results/t0/"gse280587_{cells.tsv,thinned_r0.npy} "$SITE/paper/fig3/results/t0/"
    rm -rf "$tmp"
fi
echo "site $SITE ready:"; ls "$SITE/paper/fig3/results/t1"
