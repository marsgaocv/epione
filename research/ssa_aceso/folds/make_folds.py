"""Build the fold BEDs usable while the original `scooby_bench/mm10_folds.bed` is missing.

Known facts (see docs/fold_status.md):
  * The original window grid equals epione `make_fold_bed`'s grid on mm10 (16-window blocks of 196,608 bp with the
    flank-crossing edge windows dropped): all 1,473 original fold-3 windows lie on it.
  * `gse205117/merfish_eval/fold3_windows.tsv` is the COMPLETE original fold 3 (written by
    merfish_eval/01_regions_encode.py as `folds[folds.fold == "fold3"]`). The published decoders were trained
    without folds 3 and 4, so these windows are held out for every published checkpoint.
  * The original fold-4 and train assignment cannot be recovered.

Outputs (in --outdir; 4-column BED chrom/start/end/fold, read by the unmodified reference trainer):
  eval_fold3.bed        original fold-3 windows labelled "fold4" (the label the trainer validates on), plus
                        16 grid windows outside original fold 3 labelled "fold0" so the trainer's single lr=0
                        no-op step has a training window. Use ONLY with --lr 0 to score checkpoints.
  aceso_mm10_folds_seed0.bed  INDEPENDENT split for fresh-weight training (not the original split).
                        make_fold_bed grid (unchanged implementation); original fold-3 blocks pinned to "fold3";
                        every other block permuted with numpy default_rng(0) and dealt round-robin to
                        fold0,1,2,4,5,6,7. No window dropped. Train = fold0-2,5-7, val = fold4, test = fold3.
                        Splits are whole blocks; flank-crossing windows are dropped per block by make_fold_bed, so
                        no input context crosses into another split. Never use its fold4 to score PUBLISHED
                        checkpoints (it contains windows of the original training folds); fold3 is safe.
"""
import argparse, hashlib, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--fai", required=True)
ap.add_argument("--fold3", required=True, help="gse205117/merfish_eval/fold3_windows.tsv")
ap.add_argument("--outdir", required=True)
a = ap.parse_args()

from epione.models.scooby import make_fold_bed

fai = pd.read_csv(a.fai, sep="\t", header=None)
sizes = dict(zip(fai[0], fai[1]))
os.makedirs(a.outdir, exist_ok=True)
grid = make_fold_bed(sizes, os.path.join(a.outdir, "_grid_seed0.bed"), seed=0)
grid.columns = ["chrom", "start", "end", "fold"]
f3 = pd.read_csv(a.fold3, sep="\t")[["chrom", "start", "end"]]
key = lambda d: set(zip(d.chrom, d.start.astype(int), d.end.astype(int)))
G, F3 = key(grid), key(f3)
assert len(F3) == 1473, len(F3)
assert F3 <= G, f"{len(F3 - G)} original fold-3 windows are not on the grid"
in3 = [k in F3 for k in zip(grid.chrom, grid.start, grid.end)]

# --- eval_fold3.bed
ev = f3.assign(fold="fold4")
filler = grid[[not x for x in in3]].head(16).assign(fold="fold0")
ev = pd.concat([ev, filler]).sort_values(["chrom", "start"])
ev.to_csv(os.path.join(a.outdir, "eval_fold3.bed"), sep="\t", header=False, index=False)

# --- aceso_mm10_folds_seed0.bed: independent split (replaces the earlier provisional_folds.bed, which dropped windows)
# Blocks = make_fold_bed's blocks (chrom, 16-window run). Original fold-3 blocks are pinned to "fold3"; all other
# blocks are permuted with numpy default_rng(SEED) and dealt round-robin to the remaining 7 folds.
SEED = 0
grid["block"] = list(zip(grid.chrom, (grid.start // 196608) // 16))
grid["in3"] = in3
per_block = grid.groupby("block")["in3"].agg(["all", "any"])
assert (per_block["all"] == per_block["any"]).all(), "a block is partly original fold 3"
blocks3 = set(per_block.index[per_block["all"]])
others = sorted(b for b in per_block.index if b not in blocks3)          # deterministic order before shuffling
perm = np.random.default_rng(SEED).permutation(len(others))
folds7 = ["fold0", "fold1", "fold2", "fold4", "fold5", "fold6", "fold7"]
assign = {others[i]: folds7[r % 7] for r, i in enumerate(perm)}
assign.update({b: "fold3" for b in blocks3})
ind = grid.assign(fold=grid.block.map(assign))[["chrom", "start", "end", "fold"]]
ind.to_csv(os.path.join(a.outdir, "aceso_mm10_folds_seed0.bed"), sep="\t", header=False, index=False)
os.remove(os.path.join(a.outdir, "_grid_seed0.bed"))

tr = ind[~ind.fold.isin(["fold3", "fold4"])]; va = ind[ind.fold == "fold4"]; te = ind[ind.fold == "fold3"]
assert not (key(tr) & key(va)) and not (key(tr) & F3) and not (key(va) & F3) and key(te) == F3
assert len(ind) == len(grid)
print(f"grid windows {len(grid)} in {len(per_block)} blocks; original fold3 {len(F3)} windows = {len(blocks3)} whole blocks")
print(f"independent split (seed {SEED}): train {len(tr)} (original 8,749), val fold4 {len(va)}, test fold3 {len(te)} (= original)")
print("windows per fold:", ind.fold.value_counts().sort_index().to_dict())
print(f"eval_fold3: {len(f3)} original fold-3 windows as 'fold4' + {len(filler)} filler 'fold0' windows")
for f in ("eval_fold3.bed", "aceso_mm10_folds_seed0.bed"):
    p = os.path.join(a.outdir, f)
    print(hashlib.sha256(open(p, "rb").read()).hexdigest(), f)
