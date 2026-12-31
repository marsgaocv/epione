"""R2: refit of the paper's RNA-only scVI embedding (scooby_rna), plus a panel-only cell-type labelling.

The paper's scVI weights and latents (gse205117/scooby/rna/scvi/) are not in the reproduction archive; only the scripts
are (copied to $SCRATCH/epione_work/scooby_rna_src). This script repeats the reference fit of scvi_rna.py with the same
settings (all 43,123 GSE205117 QC cells, batch = sample, filter_genes(min_counts=10), 5,000 seurat_v3 HVGs, SCVI
n_latent=30, default training, seed 0). The refit is not bit-identical to the paper's (GPU non-determinism).

Outputs (in --out):
  model/, genes.tsv, history_reference.tsv
  scvi_full.parquet       43,123 GSE205117 cells: obs_names, embedding (30-d), dataset (decoder training input)
  z_thinned_scvi.npy      tier-b cohort (9,000 cells, results/t1/cells_gse280587.tsv order) from the thinned
                          1,000-gene panel counts that ACESO's tier-b input was built from (t2/matched/input). As in
                          scvi_thinned.py: panel genes outside the HVGs are dropped and the other HVGs are 0. With
                          encode_covariates=False the latent is the reference encoder applied to the counts.
  labels_panel.tsv        tier-b cohort cell types assigned from the panel only: kNN(15) on the scVI latent of
                          GSE205117 training-sample cells whose counts were reduced to the same panel genes and
                          binomially thinned to the cohort's median depth. The cohort's given labels came from the full
                          transcriptome (t0_prep_gse280587.py, PCA-kNN), which the panel input does not have.
  info.json
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
import anndata as ad, scanpy as sc, scvi, torch
from scvi.model import SCVI
from sklearn.neighbors import KNeighborsClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--matched", required=True, help="dir with panel_r0.tsv, gse280587_cells.tsv, gse280587_thinned_r0_counts.npz")
a = ap.parse_args()
ROOT = os.environ["EPIONE_ROOT"]
R, T1 = f"{ROOT}/gse205117", f"{ROOT}/paper/fig3/results/t1"
O = a.out; os.makedirs(O, exist_ok=True)
NCPU = int(os.environ.get("NCPU", "8"))
torch.set_num_threads(NCPU); scvi.settings.seed = 0; scvi.settings.num_threads = NCPU
t0 = time.time()
log = lambda *x: print(time.strftime("%H:%M:%S"), f"{time.time() - t0:6.0f}s", *x, flush=True)

# ---- reference: verbatim logic of scvi_rna.py
cells = pd.read_csv(f"{R}/rna/cells.tsv.gz", sep="\t", index_col=0)
parts, gid5 = [], None
for s in cells["sample"].unique():
    pre = [x for x in os.listdir(f"{R}/data") if x.endswith(f"_{s}_GEX_matrix.mtx.gz")][0].rsplit("_GEX_matrix", 1)[0]
    f = pd.read_csv(f"{R}/data/{pre}_GEX_features.tsv.gz", sep="\t", header=None)
    b = pd.read_csv(f"{R}/data/{pre}_GEX_barcodes.tsv.gz", header=None)[0]
    M = sio.mmread(f"{R}/data/{pre}_GEX_matrix.mtx.gz").tocsr()
    ge = (f[2] == "Gene Expression").to_numpy()
    want = cells.index[cells["sample"] == s]
    col = pd.Index(s + "#" + b).get_indexer(want); assert (col >= 0).all(), s
    X = M[ge].T.tocsr()[col].astype(np.float32)
    g = f[0].to_numpy()[ge]
    if gid5 is None:
        gid5, sym5 = g, f[1].to_numpy()[ge]
    assert (g == gid5).all()
    parts.append(ad.AnnData(X=X, obs=pd.DataFrame({"sample": s, "dataset": "gse205117"}, index=want)))
    log(s, X.shape)
A = ad.concat(parts); A.var_names = gid5; A.var["symbol"] = sym5
del parts
A.obs["sample"] = A.obs["sample"].astype("category")
sc.pp.filter_genes(A, min_counts=10)
A.layers["counts"] = A.X.copy()
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
sc.pp.highly_variable_genes(A, n_top_genes=5000, subset=True, layer="counts", flavor="seurat_v3")
A.X = A.layers.pop("counts")
log("reference after filter + 5,000 HVG:", A.shape)
SCVI.setup_anndata(A, batch_key="sample")
ref = SCVI(A, n_latent=30)
ref.train()
hr = pd.concat({k: v.iloc[:, 0] for k, v in ref.history.items()}, axis=1)
log("reference trained:", len(hr), "epochs")
ref.save(f"{O}/model", overwrite=True, save_anndata=False)
mg = pd.DataFrame({"gene_id": A.var_names, "symbol": A.var.symbol.to_numpy()})
mg.to_csv(f"{O}/genes.tsv", sep="\t", index=False); hr.to_csv(f"{O}/history_reference.tsv", sep="\t")
Zr = ref.get_latent_representation().astype(np.float32)
pd.DataFrame({"obs_names": A.obs_names, "embedding": list(Zr), "dataset": "gse205117"}).to_parquet(f"{O}/scvi_full.parquet")
log("scvi_full.parquet", Zr.shape)

# ---- thinned tier-b panel counts -> model genes (symbol -> Ensembl id by the GSE205117 features, first occurrence)
panel = pd.read_csv(f"{a.matched}/panel_r0.tsv", sep="\t")["gene"].to_numpy()
qcells = pd.read_csv(f"{a.matched}/gse280587_cells.tsv", sep="\t")["cell"].to_numpy()
c8 = pd.read_csv(f"{T1}/cells_gse280587.tsv", sep="\t", index_col=0)
assert (qcells == c8.index.to_numpy()).all(), "matched cell order != results/t1 order"
s2id = pd.Series(gid5, index=sym5); s2id = s2id[~s2id.index.duplicated()]
mrow = pd.Series(np.arange(len(mg)), index=mg.gene_id.to_numpy())
pid = s2id.reindex(panel).to_numpy()
log("panel symbols without a GSE205117 Ensembl id:", int(pd.isna(pid).sum()))
pmod = mrow.reindex(pid).to_numpy()
use = np.flatnonzero(np.isfinite(pmod)); pmod_i = pmod[use].astype(int)
assert len(np.unique(pmod_i)) == len(pmod_i)
log(f"panel genes reaching the model: {len(use)} / {len(panel)} (paper: 634)")
Mt = sp.load_npz(f"{a.matched}/gse280587_thinned_r0_counts.npz").tocsc()
assert Mt.shape == (len(qcells), len(panel)), Mt.shape
Xt = sp.lil_matrix((len(qcells), len(mg)), dtype=np.float32); Xt[:, pmod_i] = Mt[:, use]; Xt = Xt.tocsr()


def encode(X, samples, names):
    q = ad.AnnData(X=sp.csr_matrix(X).astype(np.float32), obs=pd.DataFrame({"sample": samples}, index=names),
                   var=pd.DataFrame(index=mg.gene_id.to_numpy()))
    q.obs["sample"] = q.obs["sample"].astype("category")
    SCVI.prepare_query_anndata(q, ref)
    m = SCVI.load_query_data(q, ref); m.is_trained_ = True           # reference encoder, no query training
    return m.get_latent_representation().astype(np.float32)


Zt = encode(Xt, c8["sample"].astype(str).to_numpy(), qcells)
np.save(f"{O}/z_thinned_scvi.npy", Zt)
qtot = np.asarray(Xt.sum(1)).ravel()
log("z_thinned_scvi.npy", Zt.shape, "median model-gene counts per cell", float(np.median(qtot)))

# ---- panel-only labels: thinned reference training cells -> kNN(15)
trc = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
rows = pd.Index(A.obs_names).get_indexer(trc.index); assert (rows >= 0).all()
Xr = sp.csr_matrix(A.X[rows]).tocsc()
keep = np.zeros(len(mg), bool); keep[pmod_i] = True
Xr = sp.csr_matrix(Xr.multiply(keep[None, :]))
rtot = np.asarray(Xr.sum(1)).ravel()
p = min(1.0, float(np.median(qtot)) / float(np.median(rtot)))
rng = np.random.default_rng(0)
Xr.data = rng.binomial(Xr.data.astype(np.int64), p).astype(np.float32); Xr.eliminate_zeros()
log(f"reference panel counts thinned with p={p:.4f}: median {np.median(np.asarray(Xr.sum(1)).ravel()):.0f} vs cohort {np.median(qtot):.0f}")
Zrt = ref.get_latent_representation(ad.AnnData(X=Xr, obs=A.obs.iloc[rows].copy(), var=A.var.copy())).astype(np.float32)
knn = KNeighborsClassifier(15).fit(Zrt, trc.celltype.astype(str).to_numpy())
lab = knn.predict(Zt)
agree = float((lab == c8.celltype.astype(str).to_numpy()).mean())
pd.DataFrame({"celltype": lab}, index=c8.index).to_csv(f"{O}/labels_panel.tsv", sep="\t")
log(f"labels_panel.tsv: agreement with the given (full-transcriptome) labels {agree:.3f}")
json.dump(dict(n_ref=int(A.n_obs), n_hvg=int(A.n_vars), epochs=int(len(hr)), panel_genes_in_model=int(len(use)),
               cohort_median_counts=float(np.median(qtot)), thin_p=p, label_agreement=agree,
               scvi_tools=scvi.__version__, torch=torch.__version__, seconds=round(time.time() - t0)),
          open(f"{O}/info.json", "w"), indent=1)
log("DONE")
