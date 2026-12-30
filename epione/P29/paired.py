"""Use the exact P28 bootstrap computed from pred-1000.npy and fc.tsv by P28/report.py."""
import csv
from pathlib import Path
d=Path(__file__).resolve().parent
with (d/'paired.csv').open('w') as out:
 w=csv.writer(out)
 w.writerow(['panel','metric','windows','B','C','C_minus_B','lo95','hi95'])
 seen=set()
 for row in csv.DictReader((d.parent/'P28'/'overall.csv').open()):
    if (row['base'],row['long'])!=('B1','C1'):continue
    assert row['valid']=='2000' and row['group']=='overall'
    sign=-1 if row['metric'] in ('loss','MSE') else 1
    b,c=map(float,(row['baseline'],row['extended']))
    assert abs((c-b)-sign*float(row['gain']))<1e-15
    lo,hi=sorted(sign*float(row[k]) for k in ['gain_lo','gain_hi'])
    w.writerow([row['panel'],row['metric'],row['windows'],b,c,c-b,lo,hi])
    seen.add((row['panel'],row['metric']))
 assert len(seen)==9
