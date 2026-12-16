"""Fig 3c (PREREG_AMENDMENTS A3): heart-segment DARs in GSE280587, measured vs predicted.

Cells: tier (b) cells (results/t1/cells_gse280587.tsv) with a segment label (A / V / OFT; t0_prep_gse280587.py).
Regions: GSE280587 peak union inside the evaluated windows (as t2_metrics tier b). Pseudobulk per (embryo, segment) with
>= 10 cells; pyedger 0.2.1 QL (filterByExpr, TMM, glmQLFit, glmQLFTest), design ~ embryo + segment, contrasts A - V and
OFT - V. Measured: observed insertions. Predicted: each model's expected counts mu_c = F_c lambda_c / Lambda_c summed per
pseudobulk (thinned input). Statistic (B12b, 2026-10-29): Pearson r **and Spearman rho** of predicted vs measured logFC over **all** regions
passing filterByExpr in both, 95% CI by bootstrap over windows (1,000, seed 0). Nothing is conditioned on calling
significance: no model produces a single peak passing the differential test (n_pred_sig = 0 for every model and
contrast, against ~100 measured significant peaks), so `n_pred_sig` / `sign_agree_pred_sig` are kept in the table
as that finding, not used as metrics; per stratum pooled / within (E7.75 + E8.5) / beyond (E9); fold3 subset.
Outputs results/t3/segment_dar_<model>.tsv (per region logFC/FDR measured and predicted) and segment_dar_summary.tsv
  cpu_srun.sh 2 24G epi-scooby/bin/python t3_segment_dar.py --models flz_final,scooby_bz
"""
import argparse, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
sys.path.insert(0, os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione") + "/lib_vendor/pyedger_0.2.1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyedger as pe
from t2_metrics_lib import tier_regions, W, T0, T1  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--models", default="flz_final,scooby_bz")
ap.add_argument("--tag", default="_gpu")
ap.add_argument("--out-suffix", default="", help="separate output directory suffix for a new checkpoint comparison")
ap.add_argument("--cohort", default="gse280587_cm", help="gse280587_cm = all segment-labelled CMs (A3); gse280587 = tier-b subsample")
a = ap.parse_args()
O = T1.replace("/t1", "/t3") + ("" if a.cohort == "gse280587_cm" else "_subsample") + a.out_suffix; os.makedirs(O, exist_ok=True)
pk = pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])
ws, R, B, wb = tier_regions({"regionT", "train28", "S1"}, pk)
cells = pd.read_csv(f"{T1}/cells_{a.cohort}.tsv", sep="\t", index_col=0)
X = sp.load_npz(f"{T1}/obs_{a.cohort}.npz").tocsr()
obs = np.asarray((X @ B).todense()).astype(np.float64); F = np.asarray(X[:, wb].sum(1)).ravel().astype(np.float64)
seg = cells.segment.fillna("").astype(str).to_numpy()


def edger(C, meta, a_, b_):
    m = meta.segment.isin([a_, b_]).to_numpy(); C, meta = C[:, m], meta[m].reset_index(drop=True)
    emb = sorted(meta["sample"].unique())
    design = np.column_stack([np.ones(len(meta))] + [(meta["sample"] == e).to_numpy().astype(float) for e in emb[1:]]
                             + [(meta.segment == a_).to_numpy().astype(float)])
    y = pe.DGEList(pd.DataFrame(C), group=(meta.segment == a_).astype(int).to_numpy())
    k = np.asarray(pe.filter_by_expr(y, design=design))
    y = pe.calc_norm_factors(pe.DGEList(pd.DataFrame(C[k]).reset_index(drop=True), group=(meta.segment == a_).astype(int).to_numpy()))
    fit = pe.glm_ql_fit(y, design=design); con = np.zeros(design.shape[1]); con[-1] = 1
    tt = pe.top_tags(pe.glm_qlf_test(fit, contrast=con), n=np.inf, sort_by="none")
    lf, fd = np.full(len(C), np.nan), np.full(len(C), np.nan)
    lf[k], fd[k] = tt["logFC"].to_numpy(), tt["FDR"].to_numpy()
    return k, lf, fd


def lam_of(m):
    Ls, Ts = [], np.zeros(len(cells))
    for i in ws:
        d = np.load(f"{T1}/pred_{m}{a.tag}/{W.wid[i]}.npz")
        v = "full" if m == "scooby_rna" else "thinned"   # B12: scooby_rna's state is its scVI latent
        # scooby_rna_thinned / bolero_rna_thinned (B14) are stored under "thinned" like ACESO: matched input.
        Ls.append(d[f"R_{a.cohort}_{v}"]); Ts += d[f"T_{a.cohort}_{v}"]
    return np.hstack(Ls).astype(np.float64), Ts


summ = []
for stratum, stg in (("pooled", [7.75, 8.5, 9.0]), ("within", [7.75, 8.5]), ("beyond", [9.0])):
    cm = np.isin(seg, ["A", "V", "OFT"]) & cells.stage.isin(stg).to_numpy() & (F >= 50)
    meta = pd.DataFrame(dict(sample=cells["sample"].to_numpy()[cm], segment=seg[cm]))
    keys = [k for k, n in meta.groupby(["sample", "segment"]).size().items() if n >= 10]
    pbm = pd.DataFrame(keys, columns=["sample", "segment"])
    def pb(M):
        return np.stack([M[cm][(meta["sample"] == s).to_numpy() & (meta.segment == g).to_numpy()].sum(0) for s, g in keys], 1)
    Co = np.round(pb(obs))
    for a_, b_ in (("A", "V"), ("OFT", "V")):
        if (pbm.segment == a_).sum() < 2 or (pbm.segment == b_).sum() < 2:
            continue
        ko, lo, fo = edger(Co, pbm, a_, b_)
        for m in a.models.split(","):
            if not all(os.path.exists(f"{T1}/pred_{m}{a.tag}/{W.wid[i]}.npz") for i in ws):
                print(m, "predictions incomplete -> skipped", flush=True); continue
            lam, Lam = lam_of(m)
            mu = F[:, None] * lam / Lam[:, None]
            kp, lp, fp = edger(pb(mu), pbm, a_, b_)
            both = ko & kp
            df = R.assign(lfc_obs=lo, fdr_obs=fo, lfc_pred=lp, fdr_pred=fp, tested=both)
            df.to_csv(f"{O}/segment_dar_{m}_{a_}vs{b_}_{stratum}.tsv", sep="\t", index=False)
            r = stats.pearsonr(lp[both], lo[both])[0]
            rs = stats.spearmanr(lp[both], lo[both])[0]
            wid = R.wid.to_numpy()[both]; uw = np.unique(wid); g = np.random.default_rng(0); bt, bts = [], []
            for _ in range(1000):
                pick = g.choice(uw, len(uw)); ix = np.concatenate([np.flatnonzero(wid == u) for u in pick])
                bt.append(stats.pearsonr(lp[both][ix], lo[both][ix])[0])
                bts.append(stats.spearmanr(lp[both][ix], lo[both][ix])[0])
            f3 = both & (R.wid.map(dict(zip(W.wid, W.fold))).to_numpy() == "fold3")
            sig = both & (fp < 0.05) & (np.abs(lp) >= 1)
            summ.append(dict(model=m, contrast=f"{a_}-{b_}", stratum=stratum, n_pseudobulks=len(pbm), n_tested=int(both.sum()),
                             r=r, lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5),
                             rho=rs, rho_lo=np.percentile(bts, 2.5), rho_hi=np.percentile(bts, 97.5),
                             r_fold3=stats.pearsonr(lp[f3], lo[f3])[0] if f3.sum() > 10 else np.nan, n_fold3=int(f3.sum()),
                             n_obs_sig=int((both & (fo < 0.05) & (np.abs(lo) >= 1)).sum()), n_pred_sig=int(sig.sum()),
                             sign_agree_pred_sig=float((np.sign(lp[sig]) == np.sign(lo[sig])).mean()) if sig.sum() else np.nan))
            print(summ[-1], flush=True)
pd.DataFrame(summ).to_csv(f"{O}/segment_dar_summary.tsv", sep="\t", index=False)
