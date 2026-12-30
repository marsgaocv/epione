"""Report Pilot 12 against Pilot 11-C."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1])
def logs(p):
    return {(e['event'],e.get('step')):e for e in map(json.loads,p.read_text().splitlines())}
def row(*cols):
    print('| '+' | '.join(map(str,cols))+' |')
def table(name,*cols):
    print('\n## '+name+'\n')
    row(*cols)
    row(*['---']*len(cols))
b=logs(root/'pilot11c/metrics.jsonl')
c=logs(out/'metrics.jsonl')
a=logs(root/'pilot11a/training.jsonl')
assert c['config',None]['params']==b['config',None]['params']==466501
assert c['eval',0]['metrics']==b['eval',0]['metrics']
assert c['trained',None]['paired']==b['trained',None]['paired']
from curves import plot
plot(b,c,Path(__file__).parent)
print(f"""# Pilot 12 | {out.name}

P11-C with DNA-only Top-4 selection. The normalized DNA query scores gist keys. P11-C averages scores across heads, so all cells and heads use one set per block. Gist softmax and unfolded token attention use the full FiLM query. Modulation remains at 32 bp and retrieval at 2,048 bp.

All initial tensors and 8,000 training draws matched job 57078300, including 3,990 paired draws over 127 contrasts. The frozen ACESO fingerprint, 256 training windows and 64 validation windows and cells were checked. Seed 0, ATAC plus P11-A scaled stage KL, 8 windows x 64 cells per step, AdamW LR 1e-4, weight decay 0.01, epsilon 1e-12 (gate 1e-8), clipping 1.

![Loss curves](pilot12/loss.png)""")
table('P12 optimization, interval means','Steps','Paired draws','ATAC','Scaled stage','Total','Raw KL per paired draw')
for lo,hi in [(1,100),(101,250),(251,500),(501,1000)]:
    rows=[c['train',i] for i in range(lo,hi+1)]
    n=sum(e['paired'] for e in rows)
    row(f'{lo}-{hi}',n,*[f'{np.mean([e[k] for e in rows]):.10g}' for k in ['atac','stage','total']],
        sum((e['raw_kl'] or 0)*e['paired'] for e in rows)/n)
table('Fixed panel','Model','Step','Log Pearson','Per-cell','Specificity','Validation ATAC','Train ATAC','Gate','Jaccard')
def panel(label,n,e):
    m=e['metrics']
    row(label,n,*[f'{m[k]:.10g}' if k in m else '—' for k in ['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss']],*[f'{e[k]:.7g}' if k in e else '—' for k in ['alpha','jaccard']])
panel('Frozen ACESO',14500,a['frozen',None])
panel('Axis',4000,a['axis',None])
steps=[0,100,250,500,1000]
for n in steps:
    for name,log,key in [('P11-C',b,'eval'),('P12',c,'eval')]:
        panel(name,n,log[key,n])
table('P12 pre-Softplus correction across 64 validation windows','Step','Within-block RMS','Overall RMS','Fraction varying','Mean range')
for n in steps:
    row(n,*[f"{c['variation',n][k]:.8g}" for k in ['within_rms','total_rms','fraction','mean_range']])
y=pd.read_csv(root/'pilot10/peaks.tsv',sep='\t').logFC.to_numpy()
def score(x):
    return [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]
table('Fold-4 developmental panel','Model','Routing','Pearson','Direction accuracy','Slope','RMS log2FC change','Prediction RMS change (%)')
p10=pd.read_csv(root/'pilot10/fc.tsv',sep='\t')
for k in ['StageA','Contrast']:
    row({'StageA':'Frozen ACESO','Contrast':'Axis-Contrast'}[k],'original',*[f'{x:.8f}' for x in score(p10[k])],'—','—')
for name,folder,col in [('P11-C',root/'pilot11c','P11C'),('P12',out,'P12')]:
    f=pd.read_csv(folder/'fc.tsv',sep='\t')
    with np.load(folder/'totals.npz') as totals:
        assert totals['windows']==610
        sq=totals['sq']
    row(name,'original',*[f'{x:.8f}' for x in score(f[col])],0,0)
    results=[]
    for i,k in enumerate(['same','cross']):
        vals=[]
        for j in range(20):
            z=f[f'{k}{j}']
            vals.append(score(z)+[np.sqrt(((z-f[col])**2).mean()),100*np.sqrt(sq[1+i*20+j]/sq[0])])
        results.append(np.array(vals))
    diff=results[1]-results[0]
    for k,val in zip(['same','cross',f'cross minus same ({(diff[:,0]<0).sum()}/20 negative r differences)'],[*results,diff]):
        row(name,k,*[f'{x:.7f} ± {s:.7f}' for x,s in zip(val.mean(0),val.std(0,ddof=1))])
print('\nSwap values are means ± sample SD over 20 paired index permutations within type. Each pairing swaps 3,020 of 3,086 cells. Only selected indices change. All models use 1,228 peak-type pairs and normalization over 610 fold-4 windows. The Axis checkpoint was selected on this validation metric.')
table('Runtime','Model','Trainable adapter parameters','Training seconds for 1000 steps','Training + cache peak GiB','Developmental seconds','Developmental peak GiB')
for name,e in [('P11-C',b),('P12',c)]:
    row(name,466501,round(e['trained',None]['train_seconds'],3),round(e['trained',None]['peak'],3),round(e['done',None]['developmental_s'],2),round(e['done',None]['peak'],3))
print(f"\nP12 elapsed including the paired embedding audit {c['done',None]['seconds']:.1f} seconds. Separate timing for the frozen reference models is unavailable.")
table('SSA-only cell embedding shuffle','Model','Step','Top-4 overlap','Token attention RMS change (%)','Prediction RMS change (%)','Delta Log r','Delta per-cell r','Delta specificity','Delta loss','Token weight RMS SD across cells')
for e in map(json.loads,(out/'metrics.jsonl').read_text().splitlines()):
    if e['event']!='permutation':
        continue
    row(e['model'],e['step'],round(e['jaccard'],7),*[round(100*e['stages'][k]['relative'],7) for k in ('token_attention','predictions')],
        *[f"{e['delta'][k]:.8g}" for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss')],e['cross_cell_attention_sd'] or '-')
print('\nChanges are shuffled minus original. The same within-window permutation was applied to SSA inputs only. Readout weights, targets and base logits stayed fixed. Token attention was aligned by genomic token.')
