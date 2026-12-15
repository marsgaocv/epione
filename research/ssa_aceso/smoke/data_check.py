"""T0 data/asset check for the ACESO-sparse decoder smoke test.

Privacy: prints only file existence, sizes, shapes, counts and column names -- never record contents.
Usage: python data_check.py [--site $ACESO_SITE] [--weights $ACESO_WEIGHTS]
"""
import argparse, gzip, hashlib, os, sys
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--site", default=os.environ.get("ACESO_SITE"))
ap.add_argument("--weights", default=os.environ.get("ACESO_WEIGHTS"))
ap.add_argument("--skip-md5", action="store_true")
a = ap.parse_args()
S, W = a.site, a.weights
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


R = f"{S}/gse205117"
# --- cells table: count rows / samples only
import pandas as pd
cells = pd.read_csv(f"{R}/rna/cells.tsv.gz", sep="\t", index_col=0)
check(len(cells) == 43123, f"cells.tsv.gz rows = {len(cells)} (expected 43,123)")
print("     columns:", list(cells.columns))
samples = sorted(cells["sample"].unique()) if "sample" in cells.columns else []
check(len(samples) == 9, f"samples in cells table = {len(samples)} (expected 9)")
del cells

# --- fragment files + tabix index per sample (names/sizes only)
frag = os.listdir(f"{R}/data")
for s in samples:
    hit = [x for x in frag if x.endswith(f"_{s}_ATAC_fragments.tsv.gz")]
    ok = len(hit) == 1 and os.path.exists(f"{R}/data/{hit[0]}.tbi")
    size = os.path.getsize(f"{R}/data/{hit[0]}") / 1e9 if hit else 0
    check(ok, f"fragments + .tbi for sample #{samples.index(s)} ({size:.1f} GB)")

# --- state bank: parquet metadata only (no values read)
import pyarrow.parquet as pq
emb = f"{R}/scgpt/stage1_ft160k_mixed/embedding.parquet"
md = pq.ParquetFile(emb).metadata
check(md.num_rows == 43123, f"embedding.parquet rows = {md.num_rows}, columns = {md.num_columns} (expected 43,123 rows)")

# --- folds: windows, widths, labels
bed = f"{S}/scooby_bench/mm10_folds.bed"
if os.path.exists(bed):
    rows = [l.split("\t") for l in open(bed) if l.strip() and not l.startswith(("#", "track"))]
    widths = Counter(int(r[2]) - int(r[1]) for r in rows)
    folds = Counter(r[3].strip() for r in rows)
    print("     fold counts:", dict(sorted(folds.items())), "widths:", dict(widths))
    check(set(widths) == {196608}, "all fold windows are 196,608 bp")
    n_train = sum(v for k, v in folds.items() if k not in ("fold3", "fold4"))
    check(n_train == 8749, f"train windows (not fold3/fold4) = {n_train} (training log: 8,749)")
    check(folds.get("fold4", 0) >= 32, f"fold4 windows = {folds.get('fold4', 0)} (>= 32 needed for --val-seqs 32)")
else:
    check(False, f"fold bed missing: {bed}")

fa = f"{S}/genome/mm10/mm10.fa"
check(os.path.exists(fa) and os.path.exists(fa + ".fai"), "mm10.fa + .fai present")
check(os.path.isdir(f"{S}/external/scooby-dbfe6cd/scooby"), "scooby source present")

# --- published checkpoints (md5 values from REPRODUCE_model_training.md)
expect = {
    "aceso_sparse/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt": "4d8d707380e201ef92e5336fe352a3ac",
    "aceso_sparse/rna_encoder_stage1_ft160k_mixed.best.pt": "23eaf5bf8bda17866ed7b002f529d181",
    "aceso_sparse/decoder_ag_scooby_ft160k_mixed.best.pt": None,
}
for rel, m in expect.items():
    p = f"{W}/{rel}"
    if not os.path.exists(p):
        check(False, f"missing checkpoint {rel}"); continue
    if m and not a.skip_md5:
        check(md5(p) == m, f"md5 {rel}")
    else:
        check(True, f"present {rel} ({os.path.getsize(p)/1e6:.1f} MB)")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
