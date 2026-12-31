"""Benchmark metrics (BENCHMARK_PROTOCOL.md section 5) for every method row and tier.

Tiers: a_primary (gse205117_test x GSE205117 peaks in region T), a_secondary (gse205117_test x peaks in train28),
       b (gse280587 x GSE280587 peak union in all windows; strata pooled / within (E7.75 + E8.5) / beyond (E9)).
Single-cell metrics (SC1/SC2/SC3) are computed on the shared subsample results/t1/percell_cells_<cohort>.txt for every
method (amendment B10); pseudobulk metrics (PB1/PB2/PB3) use all cells of the tier.
Rows: sequence models from results/t1/pred_<model>/ (variants thinned / raw), reference rows type_mean, closest_k1,
      closest_k30 (observed GSE205117 training-sample insertions).
mu_c,p = F_c lambda_c,p / Lambda_c (Lambda_c = sum of lambda_c over all bins of the tier's windows).
Output results/t2/metrics.tsv (tier, stratum, method, variant, metric, value, lo, hi), results/t2/paired.tsv.
  cpu_srun.sh 4 48G /scratch/users/steorra/envs/epi-scooby/bin/python t2_metrics.py --models flz_final,scooby_bz
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione") + "/lib_vendor/pyedger_0.2.1")
ROOT = os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione")
G = f"{ROOT}/gse205117"
T0, T1, T2 = (f"{ROOT}/paper/fig3/results/{d}" for d in ("t0", "t1", "t2"))
os.makedirs(T2, exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="flz_final,scooby_bz")
ap.add_argument("--tiers", default="a_primary,a_secondary,b")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out-suffix", default="", help="write metrics<suffix>.tsv / paired<suffix>.tsv (use for partial runs)")
ap.add_argument("--tag", default="_gpu", help="prediction directory suffix (amendment B3: GPU outputs)")
ap.add_argument("--refs", default="scooby_rna,bolero_rna,scooby_bz,closest_k30,type_mean", help="paired competitors (B5/B6); skipped if absent")
a = ap.parse_args()
BIN, NB = 32, 6144
W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")
TIERS = {"a_primary": ("gse205117_test", {"regionT"}, "pk205"), "a_secondary": ("gse205117_test", {"train28"}, "pk205"),
         "b": ("gse280587", {"regionT", "train28", "S1"}, "pk280")}
PK = {"pk205": pd.read_csv(f"{G}/peaks.tsv", sep="\t"),
      "pk280": pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])}


def tier_regions(sets, pk):
    """regions fully inside the tier's windows, in window order; -> (window ids, region table, bins->regions matrix)"""
    rows, ws = [], []
    for i, w in W.iterrows():
        if w.set not in sets:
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


def rna_space(cohort, cells):
    """PCA 50 of log1p CP10k over the GSE205117 training-sample 2,000 HVGs (seurat_v3); query projected"""
    import anndata as ad, scanpy as sc
    from sklearn.decomposition import PCA
    og = pd.read_csv(f"{G}/rna/gex_orth_genes.tsv", sep="\t")
    ref = pd.read_csv(f"{G}/rna/cells.tsv.gz", sep="\t", index_col=0)
    Gr = sp.load_npz(f"{G}/rna/gex_orth_counts.npz").tocsr().astype(np.float32)
    tr = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
    ri = pd.Series(np.arange(len(ref)), index=ref.index)
    if cohort == "gse205117_test":
        Gq = Gr[ri.reindex(cells.index).to_numpy()]
    else:
        A = ad.read_h5ad(f"{T0}/gse280587.h5ad", backed="r")
        have = og.mouse.isin(A.var_names).to_numpy()
        sub = A[cells.index.to_numpy()].to_memory()
        Gq = sp.csr_matrix((cells.shape[0], len(og)), dtype=np.float32).tolil()
        Gq[:, np.flatnonzero(have)] = sp.csr_matrix(sub[:, og.mouse[have].to_numpy()].X)
        Gq = Gq.tocsr()
    Gt = Gr[ri.reindex(tr.index).to_numpy()]
    R_ = ad.AnnData(X=Gt.copy(), var=pd.DataFrame(index=og.mouse.to_numpy()))
    sc.pp.highly_variable_genes(R_, n_top_genes=2000, flavor="seurat_v3")
    hv = R_.var.highly_variable.to_numpy()
    def ln(M):
        tot = np.asarray(M.sum(1)).ravel(); tot[tot == 0] = 1
        return np.log1p(sp.csr_matrix(M.multiply(1e4 / tot[:, None]))[:, hv].toarray())
    p = PCA(50, random_state=0).fit(ln(Gt))
    Pt, Pq = p.transform(ln(Gt)), p.transform(ln(Gq))
    Pt /= np.linalg.norm(Pt, axis=1, keepdims=True); Pq /= np.linalg.norm(Pq, axis=1, keepdims=True)
    nn = np.vstack([np.argsort(-(Pq[s:s + 2048] @ Pt.T), 1)[:, :30] for s in range(0, len(Pq), 2048)])
    return nn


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


def dar(counts_pb, meta, types_ok):
    """pyedger QL type-vs-rest per type; counts_pb regions x pseudobulks; -> {type: (keep mask, logFC, FDR)}"""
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


rows, paired, store, pbstore = [], [], {}, {}
for tier in a.tiers.split(","):
    cohort, sets, pkn = TIERS[tier]
    if not os.path.exists(f"{T1}/obs_{cohort}.npz"):
        print(f"{tier}: observed counts missing -> skipped", flush=True); continue
    cells = pd.read_csv(f"{T1}/cells_{cohort}.tsv", sep="\t", index_col=0)
    lab_all = cells.celltype.astype(str).to_numpy()
    ws, R, B, wb = tier_regions(sets, PK[pkn])
    X = sp.load_npz(f"{T1}/obs_{cohort}.npz").tocsr(); XA = sp.load_npz(f"{T1}/obs_{cohort}_halfA.npz").tocsr()
    obs = np.asarray((X @ B).todense()); obsA = np.asarray((XA @ B).todense()); obsB = obs - obsA
    F = np.asarray(X[:, wb].sum(1)).ravel().astype(np.float64)
    strata = {"pooled": np.ones(len(cells), bool)}
    if cohort == "gse280587":
        strata.update(within=cells.stage.isin([7.75, 8.5]).to_numpy(), beyond=(cells.stage == 9.0).to_numpy())
    # ---- predictions: lambda (cells x regions) and Lambda_c per method row
    preds = {}
    for m in a.models.split(","):
        for v in ("thinned", "raw"):
            Ls, Ts, ok = [], np.zeros(len(cells)), True
            for i in ws:
                f = f"{T1}/pred_{m}{a.tag}/{W.wid[i]}.npz"
                if not os.path.exists(f):
                    ok = False; break
                d = np.load(f)
                if f"R_{cohort}_{v}" not in d:
                    ok = False; break
                Ls.append(d[f"R_{cohort}_{v}"]); Ts += d[f"T_{cohort}_{v}"]
            if ok:
                preds[(m, v)] = (np.hstack(Ls).astype(np.float64), Ts)
            else:
                print(f"{tier}: {m}/{v} incomplete -> skipped", flush=True)
    # B1 / B4 subset: raw input (and Bolero per cell) are evaluated on the subset; thinned on the same cells for pairing
    pc = f"{T1}/percell_cells_{cohort}.txt"
    percell = cells.index.isin(open(pc).read().split())            # B10: shared single-cell subsample, every method
    subset = cells.index.isin(open(f"{T1}/subset_raw_{cohort}.txt").read().split())
    assert (percell == subset).all(), "percell list differs from the B1/B4 subset it was copied from"
    for m in a.models.split(","):
        if (m, "thinned") in preds:
            L_, T_ = preds[(m, "thinned")]
            preds[(m, "thinned_subset")] = (np.where(subset[:, None], L_, np.nan), np.where(subset, T_, np.nan))
        if (m, "raw") in preds:
            L_, T_ = preds[(m, "raw")]
            preds[(m, "raw")] = (np.where(subset[:, None], L_, np.nan), np.where(subset, T_, np.nan))
    # bolero_rna (amendment B9/B9a; loader contributed by the bolero_rna agent, its t2_metrics_bolero_rna.py).
    # Two keys per cohort: "bolero" = DNA-only (primary row) and "boleroref" = signal-aware (secondary; reads
    # GSE205117 training-sample bulk ATAC at the evaluated regions, so it is NOT RNA-only at inference).
    BR = f"{ROOT}/paper/fig3/bolero/rna"
    brd = f"{T1}/pred_bolero_rna{a.tag}"
    for key, row in (("bolero", "bolero_rna"), ("boleroref", "bolero_rna_ref")):
        if not all(os.path.exists(f"{brd}/{W.wid[i]}.npz") for i in ws):
            print(f"{tier}: {row} predictions incomplete -> skipped", flush=True); break
        D_ = [np.load(f"{brd}/{W.wid[i]}.npz") for i in ws]
        if all(f"R_{cohort}_{key}" in d for d in D_):
            brows = D_[0][f"rows_{cohort}_{key}"]
            assert all((d[f"rows_{cohort}_{key}"] == brows).all() for d in D_)
            Lb = np.full((len(cells), len(R)), np.nan); Tb = np.full(len(cells), np.nan)
            Lb[brows] = np.hstack([d[f"R_{cohort}_{key}"] for d in D_]); Tb[brows] = sum(d[f"T_{cohort}_{key}"] for d in D_)
            preds[(row, "cell_subset")] = (Lb, Tb)
        else:
            print(f"{tier}: {row}/cell_subset incomplete -> skipped", flush=True)
        if all(f"RP_{cohort}_{key}" in d for d in D_):
            tt = pd.read_csv(f"{BR}/prep/latents/pb_{cohort}.types.tsv", sep="\t")
            RP = np.hstack([d[f"RP_{cohort}_{key}"] for d in D_]); TP = sum(d[f"TP_{cohort}_{key}"] for d in D_)
            ti = {t: i for i, t in enumerate(tt["type"].astype(str))}
            Lp = np.vstack([RP[ti[t]] if t in ti else np.full(len(R), np.nan) for t in lab_all])
            preds[(row, "type_pb")] = (Lp, np.array([TP[ti[t]] if t in ti else np.nan for t in lab_all]))
        else:
            print(f"{tier}: {row}/type_pb incomplete -> skipped", flush=True)
    bz = f"{T1}/pred_bolero_zs"
    if all(os.path.exists(f"{bz}/{W.wid[i]}.npz") for i in ws):
        D_ = [np.load(f"{bz}/{W.wid[i]}.npz") for i in ws]
        if all(f"R_{cohort}_bolero" in d for d in D_):
            brows = D_[0][f"rows_{cohort}"]
            Lb = np.full((len(cells), len(R)), np.nan); Tb = np.full(len(cells), np.nan)
            Lb[brows] = np.hstack([d[f"R_{cohort}_bolero"] for d in D_]); Tb[brows] = sum(d[f"T_{cohort}_bolero"] for d in D_)
            preds[("bolero_zs", "cell_subset")] = (Lb, Tb)
        if all(f"RP_{cohort}_bolero" in d for d in D_):
            tt = pd.read_csv(f"{ROOT}/paper/fig3/bolero/prep/latents/pb_{cohort}.types.tsv", sep="\t")
            tcol = [c for c in tt.columns if "type" in c.lower()][0]
            RP = np.hstack([d[f"RP_{cohort}_bolero"] for d in D_]); TP = sum(d[f"TP_{cohort}_bolero"] for d in D_)
            ti = {t: i for i, t in enumerate(tt[tcol].astype(str))}
            Lp = np.vstack([RP[ti[t]] if t in ti else np.full(len(R), np.nan) for t in lab_all])
            preds[("bolero_zs", "type_pb")] = (Lp, np.array([TP[ti[t]] if t in ti else np.nan for t in lab_all]))
    else:
        print(f"{tier}: Bolero predictions incomplete -> skipped", flush=True)
    Xtr = sp.load_npz(f"{T1}/obs_gse205117_train.npz").tocsr()
    trc = pd.read_csv(f"{T1}/cells_gse205117_train.tsv", sep="\t", index_col=0)
    otr = np.asarray((Xtr @ B).todense()).astype(np.float64); Ftr = np.asarray(Xtr[:, wb].sum(1)).ravel().astype(np.float64)
    lt = trc.celltype.astype(str).to_numpy()
    prof = {t: (otr[lt == t].sum(0) + 1e-3, Ftr[lt == t].sum() + 1e-3) for t in np.unique(lt)}
    L = np.vstack([prof[t][0] if t in prof else np.full(len(R), np.nan) for t in lab_all])
    preds[("type_mean", "-")] = (L, np.array([prof[t][1] if t in prof else np.nan for t in lab_all]))
    nn = rna_space(cohort, cells)
    preds[("closest_k1", "-")] = (otr[nn[:, 0]] + 1e-3, Ftr[nn[:, 0]] + 1e-3)
    preds[("closest_k30", "-")] = (np.stack([otr[n].sum(0) for n in nn]) + 1e-3, Ftr[nn].sum(1) + 1e-3)
    for sname, smask in strata.items():
        cm = smask & (F >= 50)
        lab = lab_all[cm]
        vc = pd.Series(lab).value_counts(); types = [t for t in vc.index if vc[t] >= 20 and t != "unassigned" and t in prof]
        tm = np.isin(lab, types)
        o, oA, oB, Fs = obs[cm], obsA[cm], obsB[cm], F[cm]
        keep = o[tm].sum(0) >= 20
        rh = stats.pearsonr(np.nan_to_num(resid(oA[tm], lab[tm], types)[:, keep]).ravel(), np.nan_to_num(resid(oB[tm], lab[tm], types)[:, keep]).ravel())[0]
        ceil = float(np.sqrt(max(2 * rh / (1 + rh), 0)))
        Rreal = resid(o[tm], lab[tm], types)[:, keep]
        meta = pd.DataFrame(dict(sample=cells["sample"].to_numpy()[cm], type=lab))
        pbk = meta.groupby(["sample", "type"]).size()
        okT = [t for t in types if (pbk.xs(t, level="type") >= 20).sum() >= 2] if len(pbk) else []
        pb_keys = [k for k in pbk.index if pbk[k] >= 20]
        def pb_counts(M):
            return np.stack([M[(meta["sample"] == s).to_numpy() & (meta.type == t).to_numpy()].sum(0) for s, t in pb_keys], 1)
        pbm = pd.DataFrame(pb_keys, columns=["sample", "type"])
        obs_dar = dar(np.round(pb_counts(o)), pbm, okT) if okT else {}
        for (m, v), (lam0, Lam0) in preds.items():
            fin = np.isfinite(Lam0[cm])
            if fin.sum() < 50:
                continue
            cmm = np.flatnonzero(cm)[fin]
            lab_m = lab_all[cmm]
            vc_m = pd.Series(lab_m).value_counts(); types_m = [t for t in types if vc_m.get(t, 0) >= 20]
            # all quantities below on this method's evaluable cells (all cells, or the B1/B4 subset)
            o_m, oA_m, oB_m, F_m = obs[cmm], obsA[cmm], obsB[cmm], F[cmm]
            tm_m = np.isin(lab_m, types_m)
            keep_m = o_m[tm_m].sum(0) >= 20
            Rreal_m = resid(o_m[tm_m], lab_m[tm_m], types_m)[:, keep_m]
            rh_m = stats.pearsonr(np.nan_to_num(resid(oA_m[tm_m], lab_m[tm_m], types_m)[:, keep_m]).ravel(),
                                  np.nan_to_num(resid(oB_m[tm_m], lab_m[tm_m], types_m)[:, keep_m]).ravel())[0]
            ceil_m = float(np.sqrt(max(2 * rh_m / (1 + rh_m), 0)))
            meta_m = pd.DataFrame(dict(sample=cells["sample"].to_numpy()[cmm], type=lab_m))
            pbk_m = meta_m.groupby(["sample", "type"]).size()
            okT_m = [t for t in types_m if (pbk_m.xs(t, level="type") >= 20).sum() >= 2]
            keys_m = [k for k in pbk_m.index if pbk_m[k] >= 20]
            pbm_m = pd.DataFrame(keys_m, columns=["sample", "type"])
            def pbc(M):
                return np.stack([M[(meta_m["sample"] == s_).to_numpy() & (meta_m.type == t_).to_numpy()].sum(0) for s_, t_ in keys_m], 1)
            obs_dar_m = (obs_dar if len(cmm) == cm.sum() else (dar(np.round(pbc(o_m)), pbm_m, okT_m) if okT_m else {}))
            o, Fs, lab, types, tm, keep, Rreal, ceil, okT = o_m, F_m, lab_m, types_m, tm_m, keep_m, Rreal_m, ceil_m, okT_m
            pb_counts, pbm, obs_dar_use = pbc, pbm_m, obs_dar_m
            lam_s, Lam_s = lam0[cmm], Lam0[cmm]
            mu = Fs[:, None] * lam_s / Lam_s[:, None]
            res = {}
            # ---- single-cell tier on the shared subsample only (B10); kept full length so pairs stay aligned
            sub_m = percell[cmm]
            sc_ = np.full((len(cmm), 2), np.nan)
            sc_[sub_m] = auroc_auprc(mu[sub_m], o[sub_m] >= 1)
            ok_sc = np.isfinite(sc_[:, 0])
            g = np.random.default_rng(0); n = int(ok_sc.sum()); idx_sc = np.flatnonzero(ok_sc)
            for j, nm in enumerate(("SC1_auroc", "SC2_auprc")):
                bt = [np.nanmedian(sc_[idx_sc[g.integers(0, n, n)], j]) for _ in range(a.boot)] if n else [np.nan]
                res[nm] = (float(np.nanmedian(sc_[:, j])), *np.nanpercentile(bt, [2.5, 97.5]))
            res["SC_n_cells"] = (float(n), np.nan, np.nan)
            res["SC2_prevalence"] = (float(np.median((o[sub_m] >= 1).mean(1))) if sub_m.any() else np.nan, np.nan, np.nan)
            tms = tm & sub_m                                     # within-type residual on the same subsample
            labs_ = lab[tms]
            vcs = pd.Series(labs_).value_counts(); types_s = [t for t in types if vcs.get(t, 0) >= 20]
            sel_s = np.isin(labs_, types_s)
            if sel_s.sum() >= 20 and types_s:
                os_, oAs, oBs = o[tms][sel_s], oA_m[tms][sel_s], oB_m[tms][sel_s]
                keep_s = os_.sum(0) >= 20
                Rreal_s = resid(os_, labs_[sel_s], types_s)[:, keep_s]
                rhs = stats.pearsonr(np.nan_to_num(resid(oAs, labs_[sel_s], types_s)[:, keep_s]).ravel(),
                                     np.nan_to_num(resid(oBs, labs_[sel_s], types_s)[:, keep_s]).ravel())[0]
                ceil_s = float(np.sqrt(max(2 * rhs / (1 + rhs), 0)))
                Rp = resid(mu[tms][sel_s], labs_[sel_s], types_s)[:, keep_s]
                r4 = stats.pearsonr(np.nan_to_num(Rp).ravel(), np.nan_to_num(Rreal_s).ravel())[0] if np.nanstd(Rp) > 1e-12 else np.nan
            else:
                ceil_s, r4 = np.nan, np.nan
            res["SC3_within_r"] = (float(r4), np.nan, np.nan); res["SC3_ceiling"] = (ceil_s, np.nan, np.nan)
            res["SC3_r_over_ceiling"] = (float(r4 / ceil_s) if np.isfinite(r4) and np.isfinite(ceil_s) else np.nan, np.nan, np.nan)
            pb1, pb2, amp, nk = pb_metrics(mu[tm], o[tm], Fs[tm], lab[tm], types, keep)
            P_ = len(R); g = np.random.default_rng(0)
            b1 = [pb1(g.integers(0, P_, P_)) for _ in range(a.boot)]
            res["PB1_across_peak_r"] = (pb1(np.arange(P_)), *np.percentile(b1, [2.5, 97.5]))
            g = np.random.default_rng(0)
            b2 = [pb2(g.integers(0, nk, nk)) for _ in range(a.boot)]
            res["PB2_r_diff"] = (pb2(np.arange(nk)), *np.nanpercentile(b2, [2.5, 97.5])); res["PB2_amplitude"] = (amp, np.nan, np.nan)
            pbstore[(tier, sname, m, v)] = dict(pb2=pb2, nk=nk, ncell=len(cmm))
            if okT:
                pd_ = dar(pb_counts(mu), pbm, okT)
                LFo, LFp, au = [], [], []
                for t in okT:
                    ko, lo, fo = obs_dar_use[t]; kp, lp, _ = pd_[t]; both = ko & kp
                    LFo.append(lo[both]); LFp.append(lp[both])
                    pos = (fo[both] < 0.05) & (lo[both] >= 1)
                    if pos.sum() >= 5 and (~pos).sum() >= 5:
                        au.append((stats.rankdata(lp[both])[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
                res["PB3_dar_logfc_r"] = (float(stats.pearsonr(np.concatenate(LFp), np.concatenate(LFo))[0]), np.nan, np.nan)
                pbstore[(tier, sname, m, v)]["pb3"] = {t: (pd_[t][1], obs_dar_use[t][1]) for t in okT}
                res["PB3_dar_auroc"] = (float(np.mean(au)) if au else np.nan, np.nan, np.nan)
                res["PB3_n_types"] = (len(okT), np.nan, np.nan)
            store[(tier, sname, m, v)] = sc_
            store[(tier, sname, m, v, "celltype")] = lab.astype(str)
            for k, (val, lo, hi) in res.items():
                rows.append(dict(tier=tier, stratum=sname, method=m, variant=v, metric=k, value=val, lo=lo, hi=hi,
                                 n_cells=len(cmm), n_regions=len(R), n_types=len(types)))
            print(tier, sname, m, v, {k: round(x[0], 4) if np.isfinite(x[0]) else None for k, x in res.items()}, flush=True)
        # paired PB2 (bootstrap over peaks) and PB3 (bootstrap over windows): each ACESO variant minus each reference.
        # Reference rows are stored under different variant names: "-" (observed references), "thinned" (sequence models)
        # and, for the Bolero rows, "cell_subset" (per cell) / "type_pb" (per type), so resolve per metric family.
        def refvar(rn, family):
            if rn.startswith("bolero"):
                return "cell_subset" if family == "SC" else "type_pb"
            return "-" if rn in ("type_mean", "closest_k1", "closest_k30") else "thinned"
        REFS = a.refs.split(",")
        for rn, mA in [(r_, x) for r_ in REFS for x in a.models.split(",") if x not in REFS]:
            ref = pbstore.get((tier, sname, rn, refvar(rn, "PB")))
            A2 = pbstore.get((tier, sname, mA, "thinned"))
            if ref is None or A2 is None or A2["ncell"] != ref["ncell"]:
                continue
            g = np.random.default_rng(0); nk = ref["nk"]
            bt = [A2["pb2"](ix) - ref["pb2"](ix) for ix in (g.integers(0, nk, nk) for _ in range(a.boot))]
            paired.append(dict(tier=tier, stratum=sname, variant="thinned", model=mA, ref=rn, metric="PB2_r_diff",
                               median_diff=A2["pb2"](np.arange(nk)) - ref["pb2"](np.arange(nk)),
                               lo=float(np.nanpercentile(bt, 2.5)), hi=float(np.nanpercentile(bt, 97.5)),
                               frac_aceso_better=float(np.mean(np.array(bt) > 0)), wilcoxon_p=np.nan))
            if "pb3" in A2 and "pb3" in ref:
                P_, Q_, O_, WI = [], [], [], []
                for t in set(A2["pb3"]) & set(ref["pb3"]):
                    la, lo_ = A2["pb3"][t]; ls, _ = ref["pb3"][t]
                    mk = np.isfinite(la) & np.isfinite(ls) & np.isfinite(lo_)
                    P_.append(la[mk]); Q_.append(ls[mk]); O_.append(lo_[mk]); WI.append(R.wid.to_numpy()[mk])
                P_, Q_, O_, WI = map(np.concatenate, (P_, Q_, O_, WI))
                uw = np.unique(WI); pos_w = {u: np.flatnonzero(WI == u) for u in uw}; g = np.random.default_rng(0); bt = []
                for _ in range(a.boot):
                    ix = np.concatenate([pos_w[u] for u in g.choice(uw, len(uw))])
                    bt.append(stats.pearsonr(P_[ix], O_[ix])[0] - stats.pearsonr(Q_[ix], O_[ix])[0])
                paired.append(dict(tier=tier, stratum=sname, variant="thinned", model=mA, ref=rn, metric="PB3_dar_logfc_r",
                                   median_diff=stats.pearsonr(P_, O_)[0] - stats.pearsonr(Q_, O_)[0],
                                   lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)),
                                   frac_aceso_better=float(np.mean(np.array(bt) > 0)), wilcoxon_p=np.nan))
        # paired ACESO - scooby per-cell differences (SC1, SC2)
        for v in ("thinned", "raw"):
          for rn, mA in [(r_, x) for r_ in a.refs.split(",") for x in a.models.split(",") if x not in a.refs.split(",")]:
            A_, S_ = store.get((tier, sname, mA, v)), store.get((tier, sname, rn, refvar(rn, "SC")))
            if A_ is None or S_ is None or len(A_) != len(S_):
                continue
            for j, nm in enumerate(("SC1_auroc", "SC2_auprc")):
                d = A_[:, j] - S_[:, j]; d = d[np.isfinite(d)]; g = np.random.default_rng(0)
                bt = [np.median(d[g.integers(0, len(d), len(d))]) for _ in range(a.boot)]
                paired.append(dict(tier=tier, stratum=sname, variant=v, model=mA, ref=rn, metric=nm, median_diff=float(np.median(d)),
                                   lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)),
                                   frac_aceso_better=float((d > 0).mean()), wilcoxon_p=float(stats.wilcoxon(d).pvalue)))
np.savez_compressed(f"{T2}/percell_auroc_auprc{a.out_suffix}.npz", **{"|".join(map(str, k)): v for k, v in store.items()})
pd.DataFrame(rows).to_csv(f"{T2}/metrics{a.out_suffix}.tsv", sep="\t", index=False)
pd.DataFrame(paired).to_csv(f"{T2}/paired{a.out_suffix}.tsv", sep="\t", index=False)
print("wrote", f"{T2}/metrics{a.out_suffix}.tsv", flush=True)
