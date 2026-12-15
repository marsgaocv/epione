"""Benchmark (BENCHMARK_PROTOCOL.md): evaluated windows and observed Tn5 insertions per cell.

windows: results/t1/windows.tsv = region T (28 fold3 windows of the existing benchmark, tier a primary)
         + 28 training-fold windows (numpy default_rng(0) over fold0-2, fold5-7; tier a secondary)
         + the 87 S1 chamber-locus windows of results/c3/windows.tsv (tier b, MERFISH bottom half).
Observed insertions: fragment start and end (training-target convention), each sample's own fragment file (tabix),
one sparse matrix per cohort: cells x global 32 bp bins (window order of windows.tsv), int32.
Cohorts: gse205117_test (rep2 QC cells), gse205117_train (training-sample QC cells; reference rows),
         gse280587 (WT cells passing the authors' RNA QC with a transferred type, <= 1,500 per embryo, default_rng(0)).
Outputs results/t1/{windows.tsv, obs_<cohort>.npz (X csr, cells), cells_<cohort>.tsv}
  cpu_srun.sh 2 24G python t1_observed.py --cohort gse205117_test
"""
import argparse, gzip, os, shutil, sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aceso_models as AM

ap = argparse.ArgumentParser()
ap.add_argument("--cohort", required=True, choices=["gse205117_test", "gse205117_train", "gse280587", "gse280587_cm", "windows"])
a = ap.parse_args()
O = f"{AM.ROOT}/paper/fig3/results/t1"
os.makedirs(O, exist_ok=True)
BIN, WIN, NB = 32, 196_608, 6144

# ---------------------------------------------------------------- windows
wp = f"{O}/windows.tsv"
if not os.path.exists(wp):
    folds = pd.read_csv(f"{AM.ROOT}/scooby_bench/mm10_folds.bed", sep="\t", header=None, names=["chrom", "start", "end", "fold"])
    T = [("chr7", 44236800, 46989312), ("chr15", 100859904, 103612416)]
    rt = pd.concat([folds[(folds.chrom == c) & (folds.start >= s) & (folds.end <= e)] for c, s, e in T]).assign(set="regionT")
    assert len(rt) == 28 and (rt.fold == "fold3").all()
    trf = folds[folds.fold.isin(["fold0", "fold1", "fold2", "fold5", "fold6", "fold7"])].reset_index(drop=True)
    tw = trf.iloc[np.sort(np.random.default_rng(0).choice(len(trf), 28, replace=False))].assign(set="train28")
    c3 = pd.read_csv(f"{AM.ROOT}/paper/fig3/results/c3/windows.tsv", sep="\t")
    s1 = c3[c3.purpose.str.contains("S1")][["chrom", "start", "end", "fold"]].assign(set="S1")
    W = pd.concat([rt, tw, s1]).drop_duplicates(["chrom", "start", "end"]).reset_index(drop=True)
    W.insert(0, "wid", [f"t{i:03d}" for i in range(len(W))])
    W.to_csv(wp, sep="\t", index=False)
    print(W.set.value_counts().to_dict(), flush=True)
W = pd.read_csv(wp, sep="\t")
if a.cohort == "windows":
    sys.exit()
woff = {(w.chrom, w.start): i * NB for i, w in enumerate(W.itertuples())}


def count(files_cells):
    """files_cells: list of (fragment file, {barcode: row}) -> rows, cols, half (fragment-level random half, for the
    A4 split-half ceiling: each fragment, both its insertions, goes to half 0 or 1; numpy default_rng(0))"""
    import pysam
    R, C, H = [], [], []
    hr = np.random.default_rng(0)
    for f, bc in files_cells:
        tbx = f + ".tbi"
        if not os.path.exists(tbx) and os.path.exists(f + ".tbi.gz"):
            with gzip.open(f + ".tbi.gz", "rb") as i, open(tbx + ".tmp", "wb") as o:
                shutil.copyfileobj(i, o)
            os.replace(tbx + ".tmp", tbx)
        tb = pysam.TabixFile(f)
        for w in W.itertuples():
            g0 = woff[(w.chrom, w.start)]
            for line in tb.fetch(w.chrom, max(0, w.start - 1000), w.end + 1000):
                x = line.split("\t", 4); k = bc.get(x[3])
                if k is None:
                    continue
                h = hr.random() < 0.5
                for p in (int(x[1]), int(x[2])):
                    if w.start <= p < w.end:
                        R.append(k); C.append(g0 + (p - w.start) // BIN); H.append(h)
        print(f"{os.path.basename(f)}: {len(R)} insertions so far", flush=True)
    return np.array(R, np.int64), np.array(C, np.int64), np.array(H, bool)


if a.cohort.startswith("gse205117"):
    cells = pd.read_csv(f"{AM.G}/rna/cells.tsv.gz", sep="\t", index_col=0)
    test = cells["sample"].isin(["E7.5_rep2", "E8.5_rep2", "E8.75_rep2"])
    cells = cells[test] if a.cohort == "gse205117_test" else cells[~test]
    fc = []
    for s, d in cells.groupby("sample"):
        f = [x for x in os.listdir(f"{AM.G}/data") if x.endswith(f"_{s}_ATAC_fragments.tsv.gz")][0]
        fc.append((f"{AM.G}/data/{f}", {i.split("#", 1)[1]: cells.index.get_loc(i) for i in d.index}))
else:
    import anndata as ad
    A = ad.read_h5ad(f"{AM.ROOT}/paper/fig3/results/t0/gse280587.h5ad", backed="r")
    ob = A.obs[A.obs.celltype != "unassigned"]
    if a.cohort == "gse280587_cm":          # all segment-labelled CMs (PREREG A3 segment DARs)
        cells = A.obs[A.obs.segment.isin(["A", "V", "OFT"])]
    else:
        rng = np.random.default_rng(0)
        keep = []
        for s, d in ob.groupby("sample", sort=True):
            keep += list(d.index if len(d) <= 1500 else d.index[np.sort(rng.choice(len(d), 1500, replace=False))])
        cells = ob.loc[keep]
    D = f"{AM.ROOT}/paper/fig3/data/gse280587"
    atac = {"E7.75_WT1": "GSM8600003_s1", "E7.75_WT2": "GSM8600006_s4", "E8.5_WT1": "GSM8600012_s10",
            "E8.5_WT2": "GSM8600013_s11", "E9.0_WT1": "GSM8600007_s5", "E9.0_WT2": "GSM8600010_s8"}
    fc = []
    for s, d in cells.groupby("sample"):
        fc.append((f"{D}/{atac[s]}_atac_fragments.tsv.gz", {b: cells.index.get_loc(i) for i, b in zip(d.index, d.barcode)}))
R, C, H = count(fc)
X = sp.csr_matrix((np.ones(len(R), np.int32), (R, C)), shape=(len(cells), len(W) * NB)); X.sum_duplicates()
XA = sp.csr_matrix((np.ones(H.sum(), np.int32), (R[H], C[H])), shape=X.shape); XA.sum_duplicates()
sp.save_npz(f"{O}/obs_{a.cohort}.npz", X)
sp.save_npz(f"{O}/obs_{a.cohort}_halfA.npz", XA)
cells.to_csv(f"{O}/cells_{a.cohort}.tsv", sep="\t")
print(f"{a.cohort}: {len(cells)} cells, {X.sum()} insertions in {len(W)} windows; median F_c {np.median(np.asarray(X.sum(1)).ravel()):.0f}",
      flush=True)
