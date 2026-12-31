"""Reference-only baselines for the tier-b cohort, written as pred_<name>/<wid>.npz like predict_tierb.py (so that
resid_eval.py, t3_segment_dar.py and t5_within_stage_t2.py score them unchanged). No model is involved.

Sources: GSE205117 training-sample insertions per 32 bp bin (results/t1/obs_gse205117_train.npz, the type_mean source;
rows = cells_gse205117_train.tsv, columns = windows.tsv order x 6,144 bins).
  bl_type       mean over training cells of the cell's type (= type_mean; sanity row)
  bl_typestage  mean over training cells of the cell's type at the nearest reference stage (reference stages E7.5,
                E7.75, E8.0, E8.5, E8.75; cohort E7.75 -> E7.75, E8.5 -> E8.5, E9.0 -> E8.75); falls back to the type
                mean when that (type, stage) has < --min-cells cells
  bl_knn<k>     mean over the k nearest training cells by cosine similarity of the ACESO cell state (cohort: the
                thinned-panel state the decoder reads, results/t0/gse280587_thinned_r0.npy; reference: the stage-1
                embedding the decoder was trained on). Panel-only information, unlike the paper's closest_k30 (PCA of
                the full transcriptome).
Region sum R = sum over the peak's bins (bin edges as predict_tierb.py), window total T = sum over all 6,144 bins.
A constant 1e-3 is added to R and T (as reference/t2_metrics.py closest_k*).
"""
import argparse, os
import numpy as np, pandas as pd, scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--min-cells", type=int, default=20)
ap.add_argument("--embedding", required=True, help="parquet: obs_names, embedding (reference cell states)")
a = ap.parse_args()
ROOT = os.environ["EPIONE_ROOT"]; T0, T1 = f"{ROOT}/paper/fig3/results/t0", f"{ROOT}/paper/fig3/results/t1"
BIN, NB = 32, 6144
W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")
pk = pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])
c8 = pd.read_csv(f"{T1}/cells_gse280587.tsv", sep="\t", index_col=0)
e8 = pd.read_csv(f"{T0}/gse280587_cells.tsv", sep="\t", index_col=0)
Zq = np.load(f"{T0}/gse280587_thinned_r0.npy")[pd.Series(np.arange(len(e8)), index=e8.index).reindex(c8.index).to_numpy()]
X = sp.load_npz(f"{T1}/obs_gse205117_train.npz").tocsc().astype(np.float64)
trc = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
assert X.shape == (len(trc), len(W) * NB)
lt = trc.celltype.astype(str).to_numpy()
st_r = trc.stage.astype(str).str.lstrip("E").astype(float).to_numpy()
lq = c8.celltype.astype(str).to_numpy(); st_q = c8.stage.astype(float).to_numpy()
ref_st = np.unique(st_r)
near = {s: ref_st[np.argmin(np.abs(ref_st - s))] for s in np.unique(st_q)}
print("reference stages", ref_st.tolist(), "cohort -> nearest", near, flush=True)


def group_matrix(groups):
    """list (one per cohort cell) of reference-row index arrays -> row-normalised sparse [cohort x reference]"""
    r = np.concatenate([np.full(len(g), i) for i, g in enumerate(groups)]); c = np.concatenate(groups)
    v = np.concatenate([np.full(len(g), 1.0 / len(g)) for g in groups])
    return sp.csr_matrix((v, (r, c)), shape=(len(groups), len(trc)))


by_t = {t: np.flatnonzero(lt == t) for t in np.unique(lt)}
assert all(t in by_t for t in np.unique(lq)), "cohort type without a reference"
G = {"bl_type": group_matrix([by_t[t] for t in lq])}
fb, grp = 0, []
for t, s in zip(lq, st_q):
    ix = np.flatnonzero((lt == t) & (st_r == near[s]))
    if len(ix) < a.min_cells:
        ix, fb = by_t[t], fb + 1
    grp.append(ix)
G["bl_typestage"] = group_matrix(grp)
print(f"bl_typestage: {fb}/{len(lq)} cohort cells fell back to the type mean", flush=True)
emb = pd.read_parquet(a.embedding).set_index("obs_names")
Zr = np.vstack(emb.loc[trc.index, "embedding"].values).astype(np.float32)
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
Zrn, Zqn = nz(Zr), nz(np.nan_to_num(Zq).astype(np.float32))
nn = np.vstack([np.argsort(-(Zqn[s:s + 2048] @ Zrn.T), 1)[:, :a.k] for s in range(0, len(Zqn), 2048)])
G[f"bl_knn{a.k}"] = group_matrix(list(nn))
agree = np.mean([np.mean(lt[n] == t) for n, t in zip(nn, lq)])
print(f"bl_knn{a.k}: mean fraction of neighbours with the cohort cell's type {agree:.3f}", flush=True)
bad = np.isnan(Zq[:, 0])

for name, A in G.items():
    O = f"{T1}/pred_{name}"; os.makedirs(O, exist_ok=True)
    for k, w in W.iterrows():
        Xw = X[:, k * NB:(k + 1) * NB].tocsr()
        reg = pk[(pk.chrom == w.chrom) & (pk.start >= w.start) & (pk.end <= w.end)]
        b0 = ((reg.start.to_numpy() - w.start) // BIN).astype(int)
        b1 = (-(-(reg.end.to_numpy() - w.start) // BIN)).astype(int)
        Bm = sp.csr_matrix((np.ones(int((b1 - b0).sum())), (np.concatenate([np.arange(x, y) for x, y in zip(b0, b1)]) if len(b0) else np.array([], int),
                                                            np.repeat(np.arange(len(b0)), b1 - b0))), shape=(NB, len(b0)))
        Rr = np.asarray((A @ (Xw @ Bm)).todense()) + 1e-3 if len(b0) else np.zeros((len(lq), 0))
        Tt = np.asarray(A @ Xw.sum(1)).ravel() + 1e-3
        if name == f"bl_knn{a.k}":
            Rr[bad] = np.nan; Tt[bad] = np.nan
        np.savez(f"{O}/{w.wid}.npz", idx_gse280587=reg.index.to_numpy(), R_gse280587_thinned=Rr.astype(np.float32),
                 T_gse280587_thinned=Tt.astype(np.float32))
    print("wrote", O, flush=True)
