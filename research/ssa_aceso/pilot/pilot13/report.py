"""Compare the two matched readout arms to the previously evaluated checkpoints."""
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
logs_by_model={key:logs(path/'metrics.jsonl') for key,path in
               [('P11-C',root/'pilot11c'),('P12',root/'pilot12'),('P13-A',out/'A'),('P13-B',out/'B')]}
common=logs(out/'metrics.jsonl')
assert common['verified',None]['frozen']
a,b=logs_by_model['P13-A'],logs_by_model['P13-B']
assert a['config',None]['groups']==b['config',None]['groups']
assert a['eval',0]['metrics']==b['eval',0]['metrics']
for n in range(1,1001):
    assert a['train',n]['lr']==b['train',n]['lr']
    assert len({x['train',n]['paired'] for x in logs_by_model.values()})==1

print(f"""# Pilot 13 | {out.name}

Readout-only P13-A and readout plus P11-C SSA P13-B both start at mouse ACESO step 14,500. Both replay job 57078300's 8,000 window draws, including 3,990 stage pairs, with the same ATAC and scaled stage KL objectives. The frozen parameter fingerprint was verified after both runs. The input panel uses 256 training windows and 64 fixed validation windows.

Both arms use the original ACESO readout AdamW groups with peak learning rates 4e-4 for weights and 2e-4 for biases, weight decay 1e-6 for weights only and epsilon 1e-8. The original 200-step warmup disables readout dropout. Linear decay uses the requested 1,000-step horizon. SSA has its own P11-C optimizer and unchanged initialization. Each optimizer clips its parameter set at norm 1. Both readouts use the same dropout seed and freshly computed convolution weights and logits on each forward pass.

![Loss curves](pilot13/loss.png)""")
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
    for name,log in [('P13-A',a),('P13-B',b)]:
        data=[log['train',i] for i in range(lo+1,hi+1)]
        raw=sum((e['raw_kl'] or 0)*e['paired'] for e in data)/sum(e['paired'] for e in data)
        row(name,f'{lo+1}-{hi}',*[f'{np.mean([e[k] for e in data]):.10g}' for k in ('atac','stage','total')],f'{raw:.8g}')

table('Readout checks','Model','Step','Weight LR','Gradient L2 before clipping','Step update L2','Displacement L2','Tensors changed from initial')
for n in [1,2,100,200,250,500,1000]:
    for name,log in [('P13-A',a),('P13-B',b)]:
        e,t=log['updates',n],log['train',n]
        row(name,n,*[f'{v:.8g}' for v in (t['lr'],t['grad'],e['update_l2'],e['displacement_l2'])],e['changed'])

table('P13-B correction','Step','Within-block RMS','Overall RMS','Fraction varying','Mean range')
for n in steps:
    row(n,*[f"{b['variation',n][k]:.8g}" for k in ['within_rms','total_rms','fraction','mean_range']])

y=pd.read_csv(root/'pilot10/peaks.tsv',sep='\t').logFC.to_numpy()
def score(x):
    return [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]

table('Developmental validation','Model','Routing','Log2FC Pearson','Direction accuracy','OLS slope','Log2FC change RMS','Prediction change RMS (%)')
for name,folder,col in [('Frozen ACESO',root/'pilot10','StageA'),('P11-C',root/'pilot11c','P11C'),
                        ('P12',root/'pilot12','P12'),('P13-A',out,'P13A'),('P13-B',out,'P13B'),
                        ('Axis-Contrast',root/'pilot10','Contrast')]:
    f=pd.read_csv(folder/'fc.tsv',sep='\t')
    assert len(f)==len(y)==1228 and np.isfinite(f[col]).all()
    row(name,'Original',*[f'{v:.8f}' for v in score(f[col])],'-','-')
    if col not in ('P11C','P12','P13B'):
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
    row(name,cfg.get('params',cfg.get('readout',0)+cfg.get('adapter',0)),round(t['train_seconds'],3),round(t['peak'],3),
        round(d['developmental_s'],2) if d else 'shared',round(d['peak'],3) if d else 'shared')
d=common['done',None]
print(f"""
P13 training peaks exclude the shared DNA extraction and evaluation. Earlier pilots include extraction in their peak. The shared DNA cache stage peaked at {common['cache',None]['peak']:.3f} GiB. The joint developmental evaluation took {d['developmental_s']:.2f} s, including {d['shared_dna_s']:.2f} s of shared DNA extraction, with a peak of {d['peak']:.3f} GiB. Total through evaluation was {d['gpu_hours']:.4f} GPU-hours. The two fixed reference decoders had zero pilot trainable parameters and no separate timing.
""")
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for (name,log),color in zip(logs_by_model.items(),['#807484','#427c91','#b64808','#086447']):
    for ax,k,title in zip(axes[0],['train_loss','val_loss'],['Training ATAC','Validation ATAC']):
        y=np.array([log['eval',n]['metrics'][k] for n in steps])
        ax.plot(steps,(y-y[0])*1e6,'o-',color=color,label=name,ms=4)
        ax.set_title(title+' change from initialization (1e-6)')
        ax.set_xticks(steps)
axes[0,0].legend(ncol=2,fontsize=9)
for ax,name in zip(axes[1],['P13-A','P13-B']):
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
