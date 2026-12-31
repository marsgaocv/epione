"""Shared pieces of t2_metrics.py for other benchmark scripts (same definitions)."""
import os
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione")
T0, T1 = f"{ROOT}/paper/fig3/results/t0", f"{ROOT}/paper/fig3/results/t1"
BIN, NB = 32, 6144
W = pd.read_csv(f"{T1}/windows.tsv", sep="\t")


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


