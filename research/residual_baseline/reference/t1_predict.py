"""Benchmark predictions (BENCHMARK_PROTOCOL.md sections 3-4, 6): expected rates of one sequence model on the evaluated
windows (results/t1/windows.tsv) for every cohort, from one trunk pass per window (both strands, CPU fp32 path).

Cohorts (z from scripts/t0_embed_rna.py, variants thinned / raw; MERFISH z = stage-1 z of the measured panel):
  gse205117_test  windows regionT + train28; regions = GSE205117 peaks fully inside a window
  gse280587       all windows; regions = union of the GSE280587 cellranger-arc peaks (results/t0/gse280587_peaks.bed)
  merfish_c       S1 windows only (Fig 3 bottom half); regions = results/c1/regions.tsv; cells = results/c3 cells_c + state
Per window and cohort/variant: per-cell sums of lambda over each region, and the per-cell total over all bins of the
window (lambda x the bin's non-N fraction, as the fragment generator / predict_profiles strand averaging).
The trunk embeddings are cached in fp16 (results/t1/emb_<model>/) for later read-outs.
Output results/t1/pred_<model>/<wid>.npz (resumable; --shard i/n).
  cpu_srun.sh 6 56G python t1_predict.py --model flz_final --shard 0/2
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aceso_models as AM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(AM.MODELS))
ap.add_argument("--shard", default="0/1")
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--no-cache", action="store_true")
ap.add_argument("--device", default="cpu", help="cuda: bf16 autocast as training / the fragment generator (amendment B3)")
ap.add_argument("--tag", default="", help="output suffix, e.g. _gpu (CPU and GPU outputs of one model are never mixed)")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
T1 = f"{AM.ROOT}/paper/fig3/results/t1"
T0 = f"{AM.ROOT}/paper/fig3/results/t0"
O = f"{T1}/pred_{a.model}{a.tag}"; E = f"{T1}/emb_{a.model}{a.tag}"
os.makedirs(O, exist_ok=True); os.makedirs(E, exist_ok=True)
BIN, WIN, FL, NB = 32, 196_608, 163_840, 6144
W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")
si, sn = map(int, a.shard.split("/"))

# ---------------------------------------------------------------- cohorts
def regions_in(df, w):
    return df[(df.chrom == w.chrom) & (df.start >= w.start) & (df.end <= w.end)]
pk205 = pd.read_csv(f"{AM.G}/peaks.tsv", sep="\t")
pk280 = pd.read_csv(f"{T0}/gse280587_peaks.bed", sep="\t", header=None, names=["chrom", "start", "end"])
rc1 = pd.read_csv(f"{AM.ROOT}/paper/fig3/results/c1/regions.tsv", sep="\t")
COH = {}
ct = pd.read_csv(f"{T1}/cells_gse205117_test.tsv", sep="\t", index_col=0)
t0c = pd.read_csv(f"{T0}/gse205117_test_cells.tsv", sep="\t", index_col=0)
pos = pd.Series(np.arange(len(t0c)), index=t0c.index).reindex(ct.index).to_numpy()
COH["gse205117_test"] = dict(sets={"regionT", "train28"}, regions=pk205,
                             z={v: np.load(f"{T0}/gse205117_test_{v}_r0.npy")[pos] for v in ("thinned", "raw")})
if os.path.exists(f"{T1}/cells_gse280587.tsv"):
    c8 = pd.read_csv(f"{T1}/cells_gse280587.tsv", sep="\t", index_col=0)
    e8 = pd.read_csv(f"{T0}/gse280587_cells.tsv", sep="\t", index_col=0)
    p8 = pd.Series(np.arange(len(e8)), index=e8.index).reindex(c8.index).to_numpy()
    # Z280_DIR (2026-11-19): read the cohort's states from another directory -- the 516-d v2 states of
    # v2_encode_gse280587.py when the model is an aceso_v2_* checkpoint (v1 z is a different space)
    COH["gse280587"] = dict(sets={"regionT", "train28", "S1"}, regions=pk280,
                            z={v: np.load(f"{os.environ.get('Z280_DIR', T0)}/gse280587_{v}_r0.npy")[p8] for v in ("thinned", "raw")})
else:
    print("gse280587 cohort not ready -> skipped in this run (rerun later reads cached embeddings)", flush=True)
if os.path.exists(f"{T0}/gse280587_cm_thinned_r0.npy"):    # all segment-labelled CMs (segment DARs, PREREG A3)
    cm_ = pd.read_csv(f"{T1}/cells_gse280587_cm.tsv", sep="\t", index_col=0)
    ecm = pd.read_csv(f"{T0}/gse280587_cm_cells.tsv", sep="\t", index_col=0)
    pcm = pd.Series(np.arange(len(ecm)), index=ecm.index).reindex(cm_.index).to_numpy()
    COH["gse280587_cm"] = dict(sets={"regionT", "train28", "S1"}, regions=pk280,
                               z={"thinned": np.load(f"{T0}/gse280587_cm_thinned_r0.npy")[pcm]})
mc = pd.read_csv(f"{AM.G}/merfish_frag/cells.tsv.gz", sep="\t", index_col=0, usecols=[0])
cix = pd.Series(np.arange(len(mc)), index=mc.index)
c3c = pd.read_csv(f"{AM.ROOT}/paper/fig3/results/c3/cells_c.tsv", sep="\t"); c3s = pd.read_csv(f"{AM.ROOT}/paper/fig3/results/c3/cells_state.tsv", sep="\t")
idx_m = cix.reindex(pd.unique(np.r_[c3c.cell.to_numpy(), c3s.cell.to_numpy()])).to_numpy()
np.save(f"{T1}/merfish_c_rows.npy", idx_m)
COH["merfish_c"] = dict(sets={"S1"}, regions=rc1, z={"measured": AM.merfish_z()[idx_m]})
# Fig 3 bottom half display cohorts. merfish_disp (109,766 cells) is GPU-only; MERFISH8=1 adds the small
# E8.75 cohort (3,358 cells) on either device, for the extra panel-g stage added 2026-10-29.
if a.device.startswith("cuda") or os.environ.get("MERFISH8"):
    import chambers as CB
    mfull = pd.read_csv(f"{AM.G}/merfish_frag/cells.tsv.gz", sep="\t", index_col=0)
    chm = CB.chamber(mfull)
    if a.device.startswith("cuda"):        # all CMs of E9.5, E10.5, E12.5 (PREREG A1 display)
        idx_d = np.flatnonzero(((chm.display != "non-CM") & mfull.time.isin([9.5, 10.5, 12.5])).to_numpy())
        np.save(f"{T1}/merfish_disp_rows.npy", idx_d)
        COH["merfish_disp"] = dict(sets={"S1"}, regions=rc1, z={"measured": AM.merfish_z()[idx_d]})
    if os.environ.get("MERFISH8"):
        idx_d8 = np.flatnonzero(((chm.display != "non-CM") & (mfull.time == 8.75)).to_numpy())
        np.save(f"{T1}/merfish_disp8_rows.npy", idx_d8)
        COH["merfish_disp8"] = dict(sets={"S1"}, regions=rc1, z={"measured": AM.merfish_z()[idx_d8]})
    # MERFISH_ATLAS=1 (2026-11-05): the same four display stages but **every** cell type, not only the
    # cardiomyocytes. The display cohorts above are CM-only, so they can show a within-cardiomyocyte contrast
    # and nothing else; the across-type axis is where the model is strong (D1), and MERFISH+ does carry the
    # other lineages -- endothelium, neural tube, neural crest, paraxial and pharyngeal mesoderm, epicardium,
    # gut endoderm, blood progenitors. A display cohort, not a benchmark cohort: MERFISH+ has no measured ATAC.
    if os.environ.get("MERFISH_ATLAS"):
        idx_at = np.flatnonzero((mfull.time.isin([8.75, 9.5, 10.5, 12.5])
                                 & mfull.Level1_update.notna()
                                 & (mfull.Level1_update != "Unknown")).to_numpy())
        np.save(f"{T1}/merfish_atlas_rows.npy", idx_at)
        COH["merfish_atlas"] = dict(sets={"S1"}, regions=rc1, z={"measured": AM.merfish_z()[idx_at]})
if os.environ.get("ONLY_COHORTS"):                                          # e.g. ONLY_COHORTS=gse280587
    COH = {k: v for k, v in COH.items() if k in os.environ["ONLY_COHORTS"].split(",")}
for k, v in COH.items():
    for vv, z in v["z"].items():
        print(f"cohort {k}/{vv}: {len(z)} cells, {int(np.isnan(z[:, 0]).sum())} without input", flush=True)

model, ck = AM.load(a.model, a.device)
import contextlib
AC = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if a.device.startswith("cuda") else contextlib.nullcontext


@torch.no_grad()
def readout_regions(embs, Z, b0, b1, seqd):
    """strand-averaged rates x seqd, reduced per cell chunk on the device to region sums [cells, regions] and window
    totals [cells] (never bins x cells on the host); NaN z -> NaN"""
    bad = np.isnan(Z[:, 0]); Zt = np.nan_to_num(Z).astype(np.float32)
    sd = torch.from_numpy(seqd).to(a.device)[:, None]
    tb0, tb1 = torch.as_tensor(b0, device=a.device), torch.as_tensor(b1, device=a.device)
    R_, T_ = [], []
    for c0 in range(0, len(Zt), a.chunk):
        with AC():
            p = model.forward_cell_embs_only(torch.from_numpy(Zt[c0:c0 + a.chunk])[None].to(a.device))
            f = model.forward_convs_on_emb(embs[0], *p).float()[0]
            r = model.forward_convs_on_emb(embs[1], *p).float()[0].flip(0)
        lam = ((f + r) / 2).double() * sd                                  # bins x chunk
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
    have = dict(np.load(out)) if os.path.exists(out) else {}
    todo = [(c, v) for c, d in COH.items() if w.set in d["sets"] for v in d["z"] if f"T_{c}_{v}" not in have]
    if not todo:
        continue
    x = AM.onehot_window(w.chrom, w.start, w.end)
    seqd = (x[FL:FL + WIN].sum(1) > 0).reshape(NB, BIN).mean(1).astype(np.float32)
    ep = f"{E}/{w.wid}.pt"
    if os.path.exists(ep):
        embs = [e.float().to(a.device) for e in torch.load(ep)]
    else:
        with torch.no_grad():
            embs = AM.seq_embeddings(model, x, a.device)
        if not a.no_cache:
            torch.save([e.half() for e in embs], ep + ".tmp"); os.replace(ep + ".tmp", ep)
    res = dict(have)
    for c, v in todo:
        reg = regions_in(COH[c]["regions"], w)
        b0 = ((reg.start.to_numpy() - w.start) // BIN).astype(int)
        b1 = (-(-(reg.end.to_numpy() - w.start) // BIN)).astype(int)
        res[f"idx_{c}"] = reg.index.to_numpy()
        res[f"R_{c}_{v}"], res[f"T_{c}_{v}"] = readout_regions(embs, COH[c]["z"][v], b0, b1, seqd)
    np.savez(out + ".tmp.npz", **res); os.replace(out + ".tmp.npz", out)
    nd += 1
    print(f"{w.wid} {w.set} {w.chrom}:{w.start} {[f'{c}/{v}' for c, v in todo]} ({nd}, {(time.time() - t0) / nd:.0f} s/window)", flush=True)
print("DONE", flush=True)
