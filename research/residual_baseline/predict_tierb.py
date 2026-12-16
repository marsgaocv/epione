"""Tier-b (GSE280587) benchmark predictions for one decoder, optionally in R1 residual form.

Reduced copy of reference/t1_predict.py: the gse280587 cohort only (variant thinned; the other cohorts' inputs are not
in the archive). Window input, strand averaging, the bin non-N weighting, bf16 autocast and the region/total reduction
are the same as there; the output format is the same (pred_<name>/<wid>.npz with idx_/R_/T_gse280587_thinned).
--residual: rates are multiplied per 32 bp bin by the cell's type baseline / ln 2 (train_residual_decoder.py). The
baseline is the mean scaled (x 0.05) insertion profile per GSE205117 training-sample cell of the type
(obs_gse205117_train.npz, the type_mean source), floored as in training.
  python predict_tierb.py --ckpt <path> --name r1_quick [--residual] [--shard i/n]
"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/reference")
import aceso_models as AM

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--residual", action="store_true")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--chunk", type=int, default=2048)
a = ap.parse_args()
T0, T1 = f"{AM.ROOT}/paper/fig3/results/t0", f"{AM.ROOT}/paper/fig3/results/t1"
O = f"{T1}/pred_{a.name}"; os.makedirs(O, exist_ok=True)
BIN, WIN, FL, NB, SCALE = 32, 196_608, 163_840, 6144, 0.05
BASE_EPS, LN2 = 1e-4 * SCALE, math.log(2.0)
dev = "cuda"
W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")
si, sn = map(int, a.shard.split("/"))
pk = pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])
c8 = pd.read_csv(f"{T1}/cells_gse280587.tsv", sep="\t", index_col=0)
e8 = pd.read_csv(f"{T0}/gse280587_cells.tsv", sep="\t", index_col=0)
p8 = pd.Series(np.arange(len(e8)), index=e8.index).reindex(c8.index).to_numpy()
Z = np.load(f"{T0}/gse280587_thinned_r0.npy")[p8]
lab = c8.celltype.astype(str).to_numpy()
print(f"cohort gse280587/thinned: {len(Z)} cells, {int(np.isnan(Z[:, 0]).sum())} without input", flush=True)

if a.residual:
    Xtr = sp.load_npz(f"{T1}/obs_gse205117_train.npz").tocsr()
    trc = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
    lt = trc.celltype.astype(str).to_numpy()
    types = sorted(set(lab))
    missing = [t for t in types if not (lt == t).any()]
    assert not missing, f"cohort types without a reference: {missing}"
    G = sp.csr_matrix((np.ones(len(lt), np.float32), ([types.index(t) if t in types else 0 for t in lt], np.arange(len(lt)))),
                      shape=(len(types), len(lt)))
    G = G.multiply(np.array([t in types for t in lt], np.float32)[None, :]).tocsr()
    n_t = np.asarray(G.sum(1)).ravel()
    BASE = np.asarray((G @ Xtr).todense(), np.float64) * SCALE / n_t[:, None]       # types x global bins
    cell_type = np.array([types.index(t) for t in lab])

AM.MODELS[a.name] = (a.ckpt, a.name, 32)
model, ck = AM.load(a.name, dev)
AC = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


@torch.no_grad()
def readout_regions(embs, Zc, b0, b1, seqd, base_w):
    """reference/t1_predict.py readout_regions, plus the residual baseline per bin (base_w: types x bins or None)"""
    bad = np.isnan(Zc[:, 0]); Zt = np.nan_to_num(Zc).astype(np.float32)
    sd = torch.from_numpy(seqd).to(dev)[:, None]
    tb0, tb1 = torch.as_tensor(b0, device=dev), torch.as_tensor(b1, device=dev)
    bw = None if base_w is None else torch.from_numpy(np.maximum(base_w, BASE_EPS) / LN2).to(dev)
    R_, T_ = [], []
    for c0 in range(0, len(Zt), a.chunk):
        with AC():
            p = model.forward_cell_embs_only(torch.from_numpy(Zt[c0:c0 + a.chunk])[None].to(dev))
            f = model.forward_convs_on_emb(embs[0], *p).float()[0]
            r = model.forward_convs_on_emb(embs[1], *p).float()[0].flip(0)
        lam = ((f + r) / 2).double() * sd                                  # bins x chunk
        if bw is not None:
            lam = lam * bw[:, torch.as_tensor(cell_type[c0:c0 + a.chunk], device=dev)].double()
        cum = torch.cat([torch.zeros(1, lam.shape[1], dtype=lam.dtype, device=lam.device), torch.cumsum(lam, 0)])
        R_.append((cum[tb1] - cum[tb0]).T.float().cpu().numpy()); T_.append(cum[-1].float().cpu().numpy())
    Rr, Tt = np.concatenate(R_, 0), np.concatenate(T_)
    Rr[bad] = np.nan; Tt[bad] = np.nan
    return Rr, Tt


t0, nd = time.time(), 0
for k, w in W.iterrows():
    if k % sn != si:
        continue
    out = f"{O}/{w.wid}.npz"
    if os.path.exists(out):
        continue
    x = AM.onehot_window(w.chrom, w.start, w.end)
    seqd = (x[FL:FL + WIN].sum(1) > 0).reshape(NB, BIN).mean(1).astype(np.float32)
    embs = AM.seq_embeddings(model, x, dev)
    reg = pk[(pk.chrom == w.chrom) & (pk.start >= w.start) & (pk.end <= w.end)]
    b0 = ((reg.start.to_numpy() - w.start) // BIN).astype(int)
    b1 = (-(-(reg.end.to_numpy() - w.start) // BIN)).astype(int)
    base_w = BASE[:, k * NB:(k + 1) * NB].T if a.residual else None
    R, T = readout_regions(embs, Z, b0, b1, seqd, base_w)
    np.savez(out + ".tmp.npz", idx_gse280587=reg.index.to_numpy(), R_gse280587_thinned=R, T_gse280587_thinned=T)
    os.replace(out + ".tmp.npz", out)
    nd += 1
    if nd % 10 == 0:
        print(f"{nd} windows, {(time.time() - t0) / nd:.1f} s/window", flush=True)
print(f"DONE {nd} windows -> {O}", flush=True)
