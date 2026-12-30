"""Summarize fold-4-only predictions and the 20 paired swaps."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
job=Path(sys.argv[1])
peaks=pd.read_csv(here/'peaks.tsv',sep='\t')
orig=pd.read_csv(here/'original.tsv',sep='\t')
assert peaks.iloc[:,:10].equals(orig.iloc[:,:10])
fc=pd.read_csv(job/'fc.tsv',sep='\t')
assert len(fc)==len(peaks)==1228
result=np.load(job/'totals.npz')
assert result['windows']==610
sq=result['sq']
fc['ArchiveA']=orig.iloc[:,-1]
fc['ArchiveC']=peaks.iloc[:,-1]
names=['StageA','Contrast','P7','P8','MLP','Dense']
types=sorted(peaks.celltype.unique())


def score(x,y):
    return np.array([np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]])


def row(*v):
    print('| '+' | '.join(str(x) for x in v)+' |')


def table(title,*v):
    print('\n## '+title+'\n')
    row(*v)
    row(*['---']*len(v))


def formatted(v):
    return [f'{x:.7f}' for x in v]


print('# Pilot 10 fold-4 developmental accessibility audit')
print(f'\nEvaluation {job.name}. The two ACESO checkpoints are the original 14,500-step decoder and the 4,000-step axis-contrast decoder. Pilot checkpoints use step 1,000 and the original decoder. The protocol follows 15_eval_within_type.py with depth normalization restricted to the 610 fold-4 windows containing the 1,228 selected peak-type pairs. Archived baseline values use the paper’s wider normalization panel.\n')
table('Fold-4 coverage','Type','Peak-type pairs','In 64 validation windows')
pilot=pd.read_csv(here.parent/'run-56661118/windows.tsv',sep='\t')
keep=np.zeros(len(peaks),bool)
for w in pilot[pilot.fold=='fold4'].itertuples():
    keep|=((peaks.chrom==w.chrom)&(peaks.start>=w.start)&(peaks.end<=w.end)).to_numpy()
for t in types:
    mask=peaks.celltype==t
    row(t,mask.sum(),(mask&keep).sum())
row('Total',len(peaks),keep.sum())
row('Unique peak IDs',peaks.peak_idx.nunique(),peaks[keep].peak_idx.nunique())
y=peaks.logFC.to_numpy()
table('Pooled developmental log2FC','Decoder','Pearson r','Sign fraction','OLS slope')
for k in names+['ArchiveA','ArchiveC']:
    row(k,*formatted(score(fc[k],y)))
table('Replay against archived fold-4 log2FC','Decoder','Correlation','RMS difference','Max difference after type centering')
for a,b in [('StageA','ArchiveA'),('Contrast','ArchiveC')]:
    d=fc[a]-fc[b]
    row(a,*formatted([fc[a].corr(fc[b]),np.sqrt((d*d).mean()),(d-d.groupby(peaks.celltype).transform('mean')).abs().max()]))
table('Pearson r by type','Type',*names)
for t in types:
    m=peaks.celltype==t
    row(t,*formatted([score(fc[k][m],y[m])[0] for k in names]))
table('P7 routing swaps','Condition','Pearson r','Sign fraction','OLS slope','RMS log2FC change','Relative prediction RMS %')
ref=score(fc.P7,y)
row('Original',*formatted(ref),'0','0')
samples=[]
for i,k in enumerate(['same','cross']):
    values=[]
    for j in range(20):
        x=fc[k+str(j)]
        a=np.r_[score(x,y),np.sqrt(((x-fc.P7)**2).mean()),100*np.sqrt(sq[i*20+j+1]/sq[0])]
        values.append(a)
    samples.append(np.array(values))
    row(k,*[f'{a:.7f} ± {b:.7f}' for a,b in zip(np.mean(values,0),np.std(values,0,ddof=1))])
row('Cross minus same',*[f'{a:.7f} ± {b:.7f}' for a,b in zip((samples[1]-samples[0]).mean(0),(samples[1]-samples[0]).std(0,ddof=1))])
print('\nMean ± sample SD across 20 paired permutations. Relative prediction RMS uses strand-averaged masked bin predictions across all evaluated windows and cells, before group normalization. RMS log2FC change uses the 1,228 peak-type pairs. Each pair uses the same balanced cell subsets. Unpaired cells keep their own routes. These are permutation spreads for one model and panel.')
table('Individual paired results','Pair','Same r','Cross r','Cross minus same','Same RMS log2FC change','Cross RMS log2FC change')
for i,(a,b) in enumerate(zip(*samples)):
    row(i,*formatted([a[0],b[0],b[0]-a[0],a[3],b[3]]))
