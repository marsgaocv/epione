# RB copy of reference/t5_within_stage.py, changed only on the line marked "RB:" (tier T2 only).
"""Resolution group R3 (BENCHMARK_PROTOCOL amendment B7): within-type stage DAR recovery, measured vs predicted.

Per cell type, pseudobulks per (embryo, stage) with >= 20 cells of the type.
T2 (GSE280587 tier-b cells): contrasts E8.5 vs E7.75 ('within', two embryos each) and E9 vs E8.5 ('beyond'); pyedger
  0.2.1 QL (filterByExpr, TMM, glmQLFit, glmQLFTest, design ~ stage) on measured insertions and on each method's
  expected counts; metrics over regions passing filterByExpr in both: Pearson r, OLS slope (pred on measured), sign
  agreement on measured-reproducible regions (FDR < 0.05, |logFC| >= log2 1.5); pooled over types, window-block bootstrap.
T1 (GSE205117 rep2 x region T): E8.75_rep2 vs E8.5_rep2 (one embryo per stage -> no test): logFC = log2 CPM ratio (+1),
  regions with >= 20 measured insertions; sign agreement on the top 10% |measured logFC|.
Output results/t5/within_stage.tsv
  cpu_srun.sh 2 32G epi-scooby/bin/python t5_within_stage.py --models flz_within,flz_final,ag32_scooby,scooby_bz
"""
import argparse, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
sys.path.insert(0, os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione") + "/lib_vendor/pyedger_0.2.1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyedger as pe
from t2_metrics_lib import tier_regions, W, T0, T1, ROOT
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="flz_within,flz_final,ag32_molora,ag32_scooby,scooby_bz,scooby_rna,bolero_rna")
ap.add_argument("--tag", default="_gpu")
ap.add_argument("--subsample", action="store_true", help="restrict to results/t1/percell_cells_<cohort>.txt (B10); "
                "needed for Bolero, whose per-cell conditioning only covers those cells, and run for the compared rows too")
ap.add_argument("--out-suffix", default="")
a = ap.parse_args()
O = f"{ROOT}/paper/fig3/results/t5"; os.makedirs(O, exist_ok=True)
PK = {"pk205": pd.read_csv(f"{ROOT}/gse205117/peaks.tsv", sep="\t"),
      "pk280": pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])}


def edger(C, stage, later):
    design = np.column_stack([np.ones(len(stage)), (stage == later).astype(float)])
    y = pe.DGEList(pd.DataFrame(C), group=(stage == later).astype(int))
    k = np.asarray(pe.filter_by_expr(y, design=design))
    y = pe.calc_norm_factors(pe.DGEList(pd.DataFrame(C[k]).reset_index(drop=True), group=(stage == later).astype(int)))
    tt = pe.top_tags(pe.glm_qlf_test(pe.glm_ql_fit(y, design=design), contrast=np.array([0.0, 1.0])), n=np.inf, sort_by="none")
    lf, fd = np.full(len(C), np.nan), np.full(len(C), np.nan)
    lf[k], fd[k] = tt["logFC"].to_numpy(), tt["FDR"].to_numpy()
    return k, lf, fd


def load_pred(m, cohort, ws, n, nreg):
    """-> (lam [cells, regions], Lambda [cells]); Bolero rows use their per-cell keys and cover only the B10 subsample."""
    bol = m.startswith("bolero")
    key = "bolero" if m == "bolero_rna" else "boleroref" if m == "bolero_rna_ref" else "thinned"
    d0 = f"{T1}/pred_{m}{a.tag}" if not bol else f"{T1}/pred_{m}{a.tag}"
    Ls, Ts, rows = [], np.zeros(n), None
    for i in ws:
        f = f"{d0}/{W.wid[i]}.npz"
        if not os.path.exists(f):
            return None
        d = np.load(f)
        if f"R_{cohort}_{key}" not in d:
            return None
        if bol:
            r_ = d[f"rows_{cohort}_{key}"]
            rows = r_ if rows is None else rows
            assert (r_ == rows).all()
            L = np.full((n, d[f"R_{cohort}_{key}"].shape[1]), np.nan); L[r_] = d[f"R_{cohort}_{key}"]
            T_ = np.full(n, np.nan); T_[r_] = d[f"T_{cohort}_{key}"]
            Ls.append(L); Ts = np.where(np.isnan(Ts), T_, Ts + np.nan_to_num(T_))
        else:
            Ls.append(d[f"R_{cohort}_{key}"]); Ts += d[f"T_{cohort}_{key}"]
    return np.hstack(Ls).astype(np.float64), Ts


def summarise(P, Q, Wd, sigmask):
    r = stats.pearsonr(P, Q)[0]; slope = np.polyfit(Q, P, 1)[0]
    sa = float((np.sign(P[sigmask]) == np.sign(Q[sigmask])).mean()) if sigmask.sum() else np.nan
    uw = np.unique(Wd); pos = {u: np.flatnonzero(Wd == u) for u in uw}; g = np.random.default_rng(0); bt = []
    for _ in range(1000):
        ix = np.concatenate([pos[u] for u in g.choice(uw, len(uw))]); bt.append(stats.pearsonr(P[ix], Q[ix])[0])
    return r, np.percentile(bt, 2.5), np.percentile(bt, 97.5), slope, sa, int(sigmask.sum()), len(P)


rows = []
for tier, cohort, sets, pkn in (("T2", "gse280587", {"regionT", "train28", "S1"}, "pk280"),):   # RB: T2 only (T1 inputs not archived)
    cells = pd.read_csv(f"{T1}/cells_{cohort}.tsv", sep="\t", index_col=0)
    ws, R, B, wb = tier_regions(sets, PK[pkn])
    X = sp.load_npz(f"{T1}/obs_{cohort}.npz").tocsr()
    obs = np.asarray((X @ B).todense()).astype(np.float64); F = np.asarray(X[:, wb].sum(1)).ravel().astype(np.float64)
    lab = cells.celltype.astype(str).to_numpy(); smp = cells["sample"].astype(str).to_numpy()
    stage = pd.to_numeric(cells["stage"].astype(str).str.lstrip("E"), errors="coerce").to_numpy()
    contrasts = [("t1", 8.5, 8.75)] if tier == "T1" else [("within", 7.75, 8.5), ("beyond", 8.5, 9.0)]
    preds = {m: load_pred(m, cohort, ws, len(cells), len(R)) for m in a.models.split(",")}
    if a.subsample:                                   # B10 cells only, identically for every compared row
        sub = cells.index.isin(open(f"{T1}/percell_cells_{cohort}.txt").read().split())
        F = np.where(sub, F, 0.0)                     # excluded by the F >= 50 group filter below
        print(f"{tier}: restricted to {int(sub.sum())} subsample cells", flush=True)
    for cname, s0, s1 in contrasts:
        acc = {m: ([], [], [], []) for m in preds if preds[m] is not None}
        for t in np.unique(lab):
            keys = [(e, st) for e in np.unique(smp) for st in (s0, s1)
                    if ((smp == e) & (stage == st) & (lab == t) & (F >= 50)).sum() >= 20]
            st_ = np.array([k[1] for k in keys])
            need = 1 if tier == "T1" else 2
            if (st_ == s0).sum() < need or (st_ == s1).sum() < need:
                continue
            masks = [(smp == e) & (stage == st) & (lab == t) & (F >= 50) for e, st in keys]
            Co = np.stack([obs[m_].sum(0) for m_ in masks], 1)
            if tier == "T1":
                cp = Co / Co.sum(0) * 1e6; lo = np.log2(cp[:, st_ == s1][:, 0] + 1) - np.log2(cp[:, st_ == s0][:, 0] + 1)
                ko = Co.sum(1) >= 20; sig = ko & (np.abs(lo) >= np.nanpercentile(np.abs(lo[ko]), 90)); fo = None
            else:
                ko, lo, fo = edger(np.round(Co), st_, s1); sig = ko & (fo < 0.05) & (np.abs(lo) >= np.log2(1.5))
            for m, pr in preds.items():
                if pr is None:
                    continue
                lam, Lam = pr; mu = F[:, None] * lam / Lam[:, None]
                Cp = np.stack([mu[m_].sum(0) for m_ in masks], 1)
                if tier == "T1":
                    cq = Cp / Cp.sum(0) * 1e6; lp = np.log2(cq[:, st_ == s1][:, 0] + 1) - np.log2(cq[:, st_ == s0][:, 0] + 1); both = ko
                else:
                    kp, lp, _ = edger(Cp, st_, s1); both = ko & kp
                A_ = acc[m]; A_[0].append(lp[both]); A_[1].append(lo[both]); A_[2].append(R.wid.to_numpy()[both]); A_[3].append(sig[both])
        for m, (P_, Q_, Wd, S_) in acc.items():
            if not P_:
                continue
            res = summarise(*map(np.concatenate, (P_, Q_, Wd)), np.concatenate(S_))
            rows.append(dict(tier=tier, contrast=cname, method=m, r=res[0], lo=res[1], hi=res[2], slope=res[3],
                             sign_agree=res[4], n_sig=res[5], n_tested=res[6], n_types=len(P_)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{O}/within_stage{a.out_suffix}.tsv", sep="\t", index=False)
print("wrote", f"{O}/within_stage{a.out_suffix}.tsv")
