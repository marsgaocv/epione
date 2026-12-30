"""Report the two verification jobs and the matched validation comparison."""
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
v=logs(root/'run-57072340/metrics.jsonl')
b=logs(out/'metrics.jsonl')
a=logs(root/'pilot11a/training.jsonl')
p=logs(root/'metrics-56637761.jsonl')
assert v['passed',None]['windows']==610 and b['trained',None]['draws']==8000
print(f"""# Pilot 11-B | {out.name}

P7 replay job 57072340 used the corrected P11-A evaluator and the full Pilot 10 panel. The maximum absolute error across the original and 40 swapped log2FC vectors was {v['replay',None]['max_abs_fc']:.8g}. Aggregate tolerance was 1e-7.

The four outputs of a zero-initialized linear map of each 32 bp DNA vector are shared over four groups of 384 output channels. Each factor is one plus tanh of that output. The gated P7 update is scaled elementwise before the fixed readout. Groupwise readout contraction is algebraically equivalent and avoids a cell-by-bin-by-feature tensor. Retrieval remains at 2,048 bp. All shared initial tensors, all 8,000 window draws and the frozen fingerprint were checked. The sole training loss is the original ATAC objective.""")
table('P7 replay','Source','Pearson','Direction','OLS slope')
for k in ['reference','actual']:
    row(k,*v['replay',None][k])
table('Fixed panel','Model','Step','Log Pearson','Per-cell','Specificity','Validation ATAC','Train ATAC','Gate','Jaccard')
def panel(label,n,e):
    m=e['metrics']
    row(label,n,*[f'{m[k]:.10g}' if k in m else '—' for k in ['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss']],*[f'{e[k]:.7g}' if k in e else '—' for k in ['alpha','jaccard']])
panel('Stage A',14500,a['frozen',None])
panel('Axis',4000,a['axis',None])
steps=[0,100,250,500,1000]
for n in steps:
    for name,log,key in [('P7',p,'ssa'),('P11-A',a,'eval'),('P11-B',b,'eval')]:
        panel(name,n,log[key,n])
table('Pre-Softplus correction across 64 validation windows','Step','Within-block RMS','Overall RMS','Fraction varying','Mean range')
for n in steps:
    row(n,*[f"{b['variation',n][k]:.8g}" for k in ['within_rms','total_rms','fraction','mean_range']])
y=pd.read_csv(root/'pilot10/peaks.tsv',sep='\t').logFC.to_numpy()
def score(x):
    return [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]
table('Fold-4 developmental panel','Model','Routing','Pearson','Direction accuracy','Slope','RMS log2FC change','Prediction RMS change (%)')
p10=pd.read_csv(root/'pilot10/fc.tsv',sep='\t')
for k in ['StageA','Contrast']:
    row(k,'original',*[f'{x:.8f}' for x in score(p10[k])],'—','—')
for name,folder,col in [('P7',root/'pilot10','P7'),('P11-A',root/'pilot11a','P11A'),('P11-B',out,'P11B')]:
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
for name,count,t,m,e in [('P7',460353,p['ssa',1000]['mean_step_s']*1000,p['done',None]['peak_gib'],v),('P11-A',460353,a['trained',None]['train_seconds'],a['trained',None]['peak'],logs(root/'pilot11a/evaluation.jsonl')),('P11-B',b['config',None]['params'],b['trained',None]['train_seconds'],b['trained',None]['peak'],b)]:
    row(name,count,round(t,3),round(m,3),round(e['done',None]['developmental_s'],2),round(e['done',None]['peak'],3))
print(f"\nP11-B elapsed through both evaluations {b['done',None]['seconds']:.1f} seconds. The two fixed decoders have no trainable adapter parameters. Independent training resource logs for those decoders are outside the pilot timing protocol.")
