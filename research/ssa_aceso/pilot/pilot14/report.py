"""Compare sequential and joint training on the fixed validation panels."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(sys.argv[1])
here=Path(__file__).resolve().parent
root=here.parent
steps=[0,100,250,500,1000]


def logs(file):
    return {(x['event'],x.get('step')):x for x in map(json.loads,file.read_text().splitlines())}


def row(*items):
    print('| '+' | '.join(map(str,items))+' |')


def table(title,*items):
    print(f'\n## {title}\n')
    row(*items)
    row(*['---']*len(items))


ref=logs(root/'pilot11a/training.jsonl')
prev=root/'run-57086898'
logs_by_model={key:logs(path/'metrics.jsonl') for key,path in
               [('P11-C',root/'pilot11c'),('P13-A',prev/'A'),('P13-B',prev/'B'),('P14',out)]}
common=logs_by_model['P14']
assert common['verified',None]['frozen']
assert common['replay',None]['exact_windows']==320
assert all(common['eval',n]['fingerprint']==common['verified',None]['fingerprint'] for n in steps)
assert all(len({x['train',n]['paired'] for x in logs_by_model.values()})==1 for n in range(1,1001))
print(f"""# Pilot 14 | {out.name}

Sequential training starts from P13-A step 1,000 (job 57086898). Its readout and the original ACESO backbone were frozen. Only the freshly initialized P11-C adapter and gate were optimized. Step 0 matched the direct P13-A forward exactly on 320 windows. Maximum absolute error against archived fixed-panel metrics was {common['replay',None]['max_metric_error']:.3g}. Frozen parameter versions were checked after every update and fingerprints matched at all checkpoints and after evaluation.

The 1,000 SSA steps replayed 8,000 draws with 3,990 paired stage draws, seed 0, 256 training windows and 64 validation windows. Each step accumulated eight windows with 64 cells. AdamW used LR 1e-4, weight decay 0.01, epsilon 1e-12 (gate 1e-8) and norm clipping at 1. The objective was ATAC plus the original scaled stage KL.

![Loss curves](pilot14/loss.png)""")
table('Fixed panel','Model','Step','Log Pearson','Per-cell','Specificity','Val ATAC','Train ATAC','Gate','Top-4 Jaccard')
def panel(name,n,e):
    m=e['metrics']
    row(name,n,*[f'{m[k]:.10g}' if k in m else '-' for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss')],
        *[f'{e[k]:.8g}' if e.get(k) is not None else '-' for k in ('alpha','jaccard')])
panel('Frozen ACESO',14500,ref['frozen',None])
panel('Axis-Contrast',4000,ref['axis',None])
for n in steps:
    for name,log in logs_by_model.items():
        panel(name,n,log['eval',n])

table('Training objective means','Model','Steps','ATAC','Scaled stage','Total','Raw paired KL')
for lo,hi in zip(steps,steps[1:]):
    for name,log in logs_by_model.items():
        data=[log['train',i] for i in range(lo+1,hi+1)]
        raw=sum((e['raw_kl'] or 0)*e['paired'] for e in data)/sum(e['paired'] for e in data)
        row(name,f'{lo+1}-{hi}',*[f'{np.mean([e[k] for e in data]):.10g}' for k in ('atac','stage','total')],f'{raw:.8g}')

table('P14 correction','Step','Within-block RMS','Overall RMS','Fraction varying','Mean range')
for n in steps:
    row(n,*[f"{common['variation',n][k]:.8g}" for k in ['within_rms','total_rms','fraction','mean_range']])

y=pd.read_csv(root/'pilot10/peaks.tsv',sep='\t').logFC.to_numpy()
def score(x):
    return [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]

table('Developmental validation','Model','Routing','Log2FC Pearson','Direction accuracy','OLS slope','Log2FC change RMS','Prediction change RMS (%)')
for name,folder,col in [('Frozen ACESO',root/'pilot10','StageA'),('P11-C',root/'pilot11c','P11C'),
                        ('P13-A',prev,'P13A'),('P13-B',prev,'P13B'),('P14',out,'P14'),
                        ('Axis-Contrast',root/'pilot10','Contrast')]:
    f=pd.read_csv(folder/'fc.tsv',sep='\t')
    assert len(f)==len(y)==1228 and np.isfinite(f[col]).all()
    row(name,'Original',*[f'{v:.8f}' for v in score(f[col])],'-','-')
    if col not in ('P11C','P14','P13B'):
        continue
    with np.load(folder/'totals.npz') as dat:
        assert dat['windows']==610
        sq=dat['sq']
    vals=[]
    for i,key in enumerate(['same','cross']):
        group=[]
        for j in range(20):
            x=f[f'{key}{j}']
            group.append(score(x)+[np.sqrt(((x-f[col])**2).mean()),100*np.sqrt(sq[1+20*i+j]/sq[0])])
        vals.append(np.array(group))
    diff=vals[1]-vals[0]
    for key,x in zip(['Same stage','Cross stage',f'Cross minus same ({(diff[:,0]<0).sum()}/20 negative)'],[*vals,diff]):
        row(name,key,*[f'{v:.7f} ± {s:.7f}' for v,s in zip(x.mean(0),x.std(0,ddof=1))])
print('\nThe 610 fold-4 windows cover 1,228 peak-type pairs. Swaps are means ± sample SD across 20 paired permutations of the selected indices only. The Axis-Contrast reference was selected on this validation metric.')

table('Resources','Model','Trainable parameters','Training s','Peak GiB','Developmental s','Developmental peak GiB')
for name,log in logs_by_model.items():
    t=log['trained',None]
    cfg=log['config',None]
    d=log.get(('done',None))
    row(name,cfg['params'] if 'params' in cfg else cfg['readout']+cfg['adapter'],round(t['train_seconds'],3),round(t['peak'],3),
        round(d['developmental_s'],2) if d else 'shared',round(d['peak'],3) if d else 'shared')
d=common['done',None]
print(f"""
P14 and P13 training peaks exclude feature extraction and evaluation. P11-C includes extraction. P14 DNA extraction peaked at {common['cache',None]['peak']:.3f} GiB. P14 took {d['gpu_hours']:.4f} GPU-hours through evaluation. P13-A and P13-B shared their original developmental evaluation (1,159.1 s and 10.794 GiB). The reference models were evaluated from existing results. P14 training costs count only the new SSA phase.
""")
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for (name,log),color in zip(logs_by_model.items(),['#807484','#427c91','#b64808','#086447']):
    for ax,k,title in zip(axes[0],['train_loss','val_loss'],['Training ATAC','Validation ATAC']):
        y=np.array([log['eval',n]['metrics'][k] for n in steps])
        ax.plot(steps,(y-y[0])*1e6,'o-',color=color,label=name,ms=4)
        ax.set_title(title+' change from initialization (1e-6)')
        ax.set_xticks(steps)
axes[0,0].legend(ncol=2,fontsize=9)
for ax,name in zip(axes[1],['P13-B','P14']):
    for key,label,color in [('atac','ATAC','#147e85'),('stage','Scaled stage','#7657bd'),('total','Total','#cd531b')]:
        y=np.array([logs_by_model[name]['train',i][key] for i in range(1,1001)])
        ax.plot(np.arange(25,1001,25),y.reshape(-1,25).mean(1)*1e6,label=label,color=color)
    ax.set_title(name+' training loss (1e-6), 25-step means')
    ax.set_ylim(bottom=0)
axes[1,0].legend(ncol=3,fontsize=9,loc='lower right')
for ax in axes.flat:
    ax.grid(alpha=.18)
    ax.set_xlabel('Optimizer step')
    ax.spines[['top','right']].set_visible(False)
fig.savefig(here/'loss.png',dpi=160)
