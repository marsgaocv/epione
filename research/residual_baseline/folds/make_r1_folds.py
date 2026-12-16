"""R1 fold BED: train = our seed-0 training folds; validation ('fold4') = the ORIGINAL fold 3 in exactly the row order
of eval_fold3.bed, so the 32 validation windows (random_state=0) and cells equal those of E1 (ACESO stage-A best
scored 0.1561 there); our seed-0 fold 4 is relabelled 'fold3' and thus excluded from training and validation."""
import sys
import pandas as pd
seed0, ev, out = sys.argv[1:4]
cols = ["chrom", "start", "end", "fold"]
s = pd.read_csv(seed0, sep="\t", header=None, names=cols); e = pd.read_csv(ev, sep="\t", header=None, names=cols)
f3 = s[s.fold == "fold3"]; ev4 = e[e.fold == "fold4"]
assert set(map(tuple, f3[cols[:3]].values)) == set(map(tuple, ev4[cols[:3]].values)), "seed-0 fold 3 != original fold 3"
tr = s[~s.fold.isin(["fold3", "fold4"])]
ex = s[s.fold == "fold4"].assign(fold="fold3")
r = pd.concat([tr, ex, ev4]).reset_index(drop=True)
r.to_csv(out, sep="\t", header=False, index=False)
print(r.fold.value_counts().sort_index().to_dict())
