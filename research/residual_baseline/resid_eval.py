"""Residual-baseline experiment R0: type_mean baseline + ACESO residual, post hoc (no training).

Rows (tier b = GSE280587 cohort x GSE280587 peak union, as the paper's Fig 3 benchmark):
  aceso       ACESO-sparse predictions (pred_ag32_scooby_axesw_s4000_gpu, variant thinned)
  type_mean   observed GSE205117 training-sample insertions pooled per cell type (as reference/t2_metrics.py)
  comb_log    log-space additive residual: log q = log q_type + (log a_c - log abar_type)
  comb_add    count-space additive residual: q = max(q_type + (a_c - abar_type), 0)
where a_c = ACESO's per-cell share of the window total (lambda / Lambda), q_type = type_mean's share, and
abar_type = mean of a over the cohort's cells of that type (predictions only; labels are the RNA-derived
cell types that type_mean already uses).

Metric definitions are copied from reference/t2_metrics.py (auroc_auprc, pb_metrics, resid, PB1/PB2 bootstrap).
Differences from the paper's harness, by necessity (inputs not in the archive):
  - SC1/SC2/SC3 use every evaluable cell, not the paper's shared subsample list (percell_cells_*.txt missing);
  - SC3 has no split-half ceiling (GSE280587 fragments, hence obs_*_halfA, are not available);
  - PB3 runs only if pyedger is importable ($EPIONE_ROOT/lib_vendor/pyedger_0.2.1, the wheel unzipped).
So absolute values are not the paper's; rows within one run are compared like for like.
Outputs: <out>/metrics.tsv, <out>/paired.tsv. Logs carry aggregates only.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="pred_ag32_scooby_axesw_s4000_gpu", help="the ACESO row (also used for comb_*)")
ap.add_argument("--extra", default="", help="more sequence-model rows: name=pred_dir,... (e.g. r1=pred_r1_quick)")
ap.add_argument("--no-comb", action="store_true", help="skip the post-hoc comb_log / comb_add rows")
ap.add_argument("--windows", default="available", help="'available' = every window with a prediction file, or wids")
ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--out", required=True)
a = ap.parse_args()
ROOT = os.environ["EPIONE_ROOT"]
T0, T1 = f"{ROOT}/paper/fig3/results/t0", f"{ROOT}/paper/fig3/results/t1"
BIN, NB, COH = 32, 6144, "gse280587"
os.makedirs(a.out, exist_ok=True)
t_start = time.time()

W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")
P = f"{T1}/{a.pred}"
EXTRA = dict(kv.split("=", 1) for kv in a.extra.split(",") if kv)
avail = {f[:-4] for f in os.listdir(P) if f.endswith(".npz")}
for _d in EXTRA.values():
    avail &= {f[:-4] for f in os.listdir(f"{T1}/{_d}") if f.endswith(".npz")}
want = avail if a.windows == "available" else set(a.windows.split(","))
assert want <= avail, f"missing predictions: {sorted(want - avail)}"
pk = pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])


def regions(wids):
    """reference/t2_metrics_lib.tier_regions restricted to a window id set (same region order and bin map)"""
    rows, ws = [], []
    for i, w in W.iterrows():
        if w.wid not in wids:
            continue
        r = pk[(pk.chrom == w.chrom) & (pk.start >= w.start) & (pk.end <= w.end)].copy()
        r["wid"], r["pidx"] = w.wid, r.index
        r["b0"] = i * NB + (r.start - w.start) // BIN
        r["b1"] = i * NB + (-(-(r.end - w.start) // BIN))
        rows.append(r); ws.append(i)
    R = pd.concat(rows).reset_index(drop=True)
    I, J = [], []
    for j, (b0, b1) in enumerate(zip(R.b0, R.b1)):
        I += list(range(b0, b1)); J += [j] * (b1 - b0)
    B = sp.csr_matrix((np.ones(len(I), np.float32), (I, J)), shape=(len(W) * NB, len(R)))
    wb = np.concatenate([np.arange(i * NB, (i + 1) * NB) for i in ws])
    return ws, R, B, wb


# ---- copied verbatim from reference/t2_metrics.py
def auroc_auprc(score, y):
    """per-cell AUROC / AUPRC over regions (rows = cells)"""
    from sklearn.metrics import average_precision_score
    out = np.full((len(y), 2), np.nan)
    for i in range(len(y)):
        yi = y[i]; n1 = yi.sum(); n0 = len(yi) - n1
        if n1 < 5 or n0 < 5 or not np.isfinite(score[i]).all():
            continue
        rk = stats.rankdata(score[i])
        out[i, 0] = (rk[yi].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        out[i, 1] = average_precision_score(yi, score[i])
    return out


def pb_metrics(mu, obs, F, lab, types, keep):
    """PB1 (A1) and PB2 (A2) from cells x regions expected / observed; CPM over all window bins (sum F)"""
    P = np.vstack([mu[lab == t].sum(0) for t in types]); Ob = np.vstack([obs[lab == t].sum(0) for t in types])
    Ft = np.array([F[lab == t].sum() for t in types])
    Lp, Lo = np.log2(P / Ft[:, None] * 1e6 + 1), np.log2(Ob / Ft[:, None] * 1e6 + 1)
    pb1 = lambda ix: float(np.mean([stats.pearsonr(Lp[i, ix], Lo[i, ix])[0] for i in range(len(types))]))
    def l2(X):
        return np.log2(X / X.sum(1, keepdims=True) * 1e6 + 1)[:, keep]
    dp, do = l2(P), l2(Ob); dp, do = dp - dp.mean(0), do - do.mean(0)
    def sr(x, y):
        return stats.pearsonr(x, y)[0] if x.std() > 0 and y.std() > 0 else np.nan
    pb2 = lambda ix: float(np.nanmean([sr(dp[i, ix], do[i, ix]) for i in range(len(types))]))
    amp = float(np.mean([dp[i].std() / do[i].std() for i in range(len(types))]))
    return pb1, pb2, amp, int(keep.sum())


def resid(X, lab, types):
    X = X / np.maximum(X.sum(1, keepdims=True), 1e-12); Rr = np.full_like(X, np.nan)
    for t in types:
        ix = lab == t; Rr[ix] = X[ix] - X[ix].mean(0)
    return Rr
# ---- end of copy


ws, R, B, wb = regions(want)
cells = pd.read_csv(f"{T1}/cells_{COH}.tsv", sep="\t", index_col=0)
lab_all = cells.celltype.astype(str).to_numpy()
X = sp.load_npz(f"{T1}/obs_{COH}.npz").tocsr()
obs = np.asarray((X @ B).todense()).astype(np.float64)
F = np.asarray(X[:, wb].sum(1)).ravel().astype(np.float64)

# ACESO (lambda per region, Lambda per cell summed over the evaluated windows)
Ls, Ts = [], np.zeros(len(cells))
for i in ws:
    d = np.load(f"{P}/{W.wid[i]}.npz")
    assert (d[f"idx_{COH}"] == R.pidx[R.wid == W.wid[i]].to_numpy()).all(), f"region order differs in {W.wid[i]}"
    Ls.append(d[f"R_{COH}_thinned"]); Ts += d[f"T_{COH}_thinned"]
L_ac = np.hstack(Ls).astype(np.float64)
preds = {"aceso": (L_ac, Ts)}
for nm, dname in EXTRA.items():
    Le, Te = [], np.zeros(len(cells))
    for i in ws:
        d = np.load(f"{T1}/{dname}/{W.wid[i]}.npz")
        assert (d[f"idx_{COH}"] == R.pidx[R.wid == W.wid[i]].to_numpy()).all(), f"region order differs in {dname}/{W.wid[i]}"
        Le.append(d[f"R_{COH}_thinned"]); Te += d[f"T_{COH}_thinned"]
    preds[nm] = (np.hstack(Le).astype(np.float64), Te)

# type_mean (reference/t2_metrics.py definition)
Xtr = sp.load_npz(f"{T1}/obs_gse205117_train.npz").tocsr()
trc = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
otr = np.asarray((Xtr @ B).todense()).astype(np.float64); Ftr = np.asarray(Xtr[:, wb].sum(1)).ravel().astype(np.float64)
lt = trc.celltype.astype(str).to_numpy()
prof = {t: (otr[lt == t].sum(0) + 1e-3, Ftr[lt == t].sum() + 1e-3) for t in np.unique(lt)}
preds["type_mean"] = (np.vstack([prof[t][0] if t in prof else np.full(len(R), np.nan) for t in lab_all]),
                      np.array([prof[t][1] if t in prof else np.nan for t in lab_all]))

# residual combinations, on the share scale (Lambda = 1)
share = L_ac / Ts[:, None]
q = np.full_like(share, np.nan); res_log = np.full_like(share, np.nan); res_add = np.full_like(share, np.nan)
for t in np.unique(lab_all):
    if t not in prof:
        continue
    ix = lab_all == t
    abar = share[ix].mean(0)
    q[ix] = prof[t][0] / prof[t][1]
    res_log[ix] = np.log(share[ix]) - np.log(abar)
    res_add[ix] = share[ix] - abar
ones = np.where(np.isfinite(q[:, 0]), 1.0, np.nan)
if not a.no_comb:
    preds["comb_log"] = (q * np.exp(res_log), ones)
    preds["comb_add"] = (np.maximum(q + res_add, 0) + 1e-12, ones)
print(f"windows {len(ws)}, regions {len(R)}, cells {len(cells)}, types with a reference {sum(t in prof for t in np.unique(lab_all))}"
      f"/{len(np.unique(lab_all))}; comb_add clipped at 0: {float(np.mean(q + res_add < 0)):.4f} of entries", flush=True)

sys.path.insert(0, os.environ.get("EPIONE_ROOT", "") + "/lib_vendor/pyedger_0.2.1")   # as reference/t2_metrics.py
try:
    import pyedger  # noqa: F401
    HAVE_EDGER = True
except ImportError:
    HAVE_EDGER = False
    print("pyedger not importable -> PB3 skipped", flush=True)

def dar(counts_pb, meta, types_ok):
    """verbatim from reference/t2_metrics.py: pyedger QL type-vs-rest per type; -> {type: (keep mask, logFC, FDR)}"""
    import pyedger as pe
    out = {}
    samples = sorted(meta["sample"].unique())
    for t in types_ok:
        isT = (meta.type == t).to_numpy().astype(float)
        design = np.column_stack([np.ones(len(meta))] + [(meta["sample"] == s).to_numpy().astype(float) for s in samples[1:]] + [isT])
        y = pe.DGEList(pd.DataFrame(counts_pb), group=isT.astype(int))
        k = np.asarray(pe.filter_by_expr(y, design=design))
        y = pe.DGEList(pd.DataFrame(counts_pb[k]).reset_index(drop=True), group=isT.astype(int))
        y = pe.calc_norm_factors(y)
        fit = pe.glm_ql_fit(y, design=design)
        con = np.zeros(design.shape[1]); con[-1] = 1
        tt = pe.top_tags(pe.glm_qlf_test(fit, contrast=con), n=np.inf, sort_by="none")
        lf = np.full(len(counts_pb), np.nan); fd = np.full(len(counts_pb), np.nan)
        lf[k], fd[k] = tt["logFC"].to_numpy(), tt["FDR"].to_numpy()
        out[t] = (k, lf, fd)
    return out


obs_dar_cache = {}
strata = {"pooled": np.ones(len(cells), bool), "within": cells.stage.isin([7.75, 8.5]).to_numpy(),
          "beyond": (cells.stage == 9.0).to_numpy()}
rows, paired = [], []
for sname, smask in strata.items():
    cm0 = smask & (F >= 50)
    common = cm0.copy()                                       # cells every row can score (pairing)
    for _, (l0, L0) in preds.items():
        common &= np.isfinite(L0)
    sc_store = {}
    for m, (lam0, Lam0) in preds.items():
        cmm = np.flatnonzero(common)
        lab = lab_all[cmm]
        vc = pd.Series(lab).value_counts(); types = [t for t in vc.index if vc[t] >= 20 and t != "unassigned" and t in prof]
        tm = np.isin(lab, types)
        o, Fs = obs[cmm], F[cmm]
        keep = o[tm].sum(0) >= 20
        mu = Fs[:, None] * lam0[cmm] / Lam0[cmm][:, None]
        res = {}
        sc_ = auroc_auprc(mu, o >= 1); sc_store[m] = sc_
        ok = np.isfinite(sc_[:, 0]); idx = np.flatnonzero(ok); n = len(idx); g = np.random.default_rng(0)
        for j, nm in enumerate(("SC1_auroc", "SC2_auprc")):
            bt = [np.nanmedian(sc_[idx[g.integers(0, n, n)], j]) for _ in range(a.boot)] if n else [np.nan]
            res[nm] = (float(np.nanmedian(sc_[:, j])), *np.nanpercentile(bt, [2.5, 97.5]))
        Rreal = resid(o[tm], lab[tm], types)[:, keep]
        Rp = resid(mu[tm], lab[tm], types)[:, keep]
        r4 = stats.pearsonr(np.nan_to_num(Rp).ravel(), np.nan_to_num(Rreal).ravel())[0] if np.nanstd(Rp) > 1e-12 else np.nan
        res["SC3_within_r"] = (float(r4), np.nan, np.nan)
        pb1, pb2, amp, nk = pb_metrics(mu[tm], o[tm], Fs[tm], lab[tm], types, keep)
        P_ = len(R); g = np.random.default_rng(0)
        b1 = [pb1(g.integers(0, P_, P_)) for _ in range(a.boot)]
        res["PB1_across_peak_r"] = (pb1(np.arange(P_)), *np.percentile(b1, [2.5, 97.5]))
        g = np.random.default_rng(0)
        b2 = [pb2(g.integers(0, nk, nk)) for _ in range(a.boot)]
        res["PB2_r_diff"] = (pb2(np.arange(nk)), *np.nanpercentile(b2, [2.5, 97.5])); res["PB2_amplitude"] = (amp, np.nan, np.nan)
        if HAVE_EDGER:    # PB3 as reference/t2_metrics.py (all cells of the stratum, >= 20 per pseudobulk)
            meta = pd.DataFrame(dict(sample=cells["sample"].to_numpy()[cmm], type=lab))
            pbk = meta.groupby(["sample", "type"]).size()
            okT = [t for t in types if (pbk.xs(t, level="type") >= 20).sum() >= 2] if len(pbk) else []
            keys = [k for k in pbk.index if pbk[k] >= 20]
            pbm = pd.DataFrame(keys, columns=["sample", "type"])
            pbc = lambda M: np.stack([M[(meta["sample"] == s_).to_numpy() & (meta.type == t_).to_numpy()].sum(0) for s_, t_ in keys], 1)
            if okT:
                if sname not in obs_dar_cache:
                    obs_dar_cache[sname] = dar(np.round(pbc(o)), pbm, okT)
                od, pd_ = obs_dar_cache[sname], dar(pbc(mu), pbm, okT)
                LFo, LFp, au = [], [], []
                for t in okT:
                    ko, lo, fo = od[t]; kp, lp, _ = pd_[t]; both = ko & kp
                    LFo.append(lo[both]); LFp.append(lp[both])
                    pos = (fo[both] < 0.05) & (lo[both] >= 1)
                    if pos.sum() >= 5 and (~pos).sum() >= 5:
                        au.append((stats.rankdata(lp[both])[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
                res["PB3_dar_logfc_r"] = (float(stats.pearsonr(np.concatenate(LFp), np.concatenate(LFo))[0]), np.nan, np.nan)
                res["PB3_dar_auroc"] = (float(np.mean(au)) if au else np.nan, np.nan, np.nan)
                res["PB3_n_types"] = (float(len(okT)), np.nan, np.nan)
        for k, (val, lo, hi) in res.items():
            rows.append(dict(stratum=sname, method=m, metric=k, value=val, lo=lo, hi=hi,
                             n_cells=len(cmm), n_regions=len(R), n_types=len(types)))
        print(sname, m, {k: round(x[0], 4) if np.isfinite(x[0]) else None for k, x in res.items()}, flush=True)
    # paired per-cell SC1/SC2 differences on the common cells
    for mA in [m for m in preds if m != "type_mean"]:
        for ref in ("type_mean", "aceso"):
            if mA == ref:
                continue
            for j, nm in enumerate(("SC1_auroc", "SC2_auprc")):
                dlt = sc_store[mA][:, j] - sc_store[ref][:, j]; dlt = dlt[np.isfinite(dlt)]
                g = np.random.default_rng(0); n = len(dlt)
                bt = [np.median(dlt[g.integers(0, n, n)]) for _ in range(a.boot)] if n else [np.nan]
                paired.append(dict(stratum=sname, model=mA, ref=ref, metric=nm, median_diff=float(np.median(dlt)) if n else np.nan,
                                   lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5),
                                   frac_better=float(np.mean(dlt > 0)) if n else np.nan, n_cells=n))
pd.DataFrame(rows).to_csv(f"{a.out}/metrics.tsv", sep="\t", index=False)
pd.DataFrame(paired).to_csv(f"{a.out}/paired.tsv", sep="\t", index=False)
print(f"done in {time.time() - t_start:.0f} s -> {a.out}", flush=True)
