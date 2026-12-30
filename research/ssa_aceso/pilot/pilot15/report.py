"""Summarize the readout continuation and matched timing run."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(sys.argv[1])
here=Path(__file__).resolve().parent
root=here.parent
def events(folder):
    return [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
def logs(folder):
    return {(e['event'],e.get('step')):e for e in events(folder)}
def row(*cols):
    print('| '+' | '.join(map(str,cols))+' |')
def table(title,*cols):
    print('\n## '+title+'\n')
    row(*cols)
    row(*['---']*len(cols))

prev=root/'run-57086898'
seq=root/'run-57098311'
a,b,c,d=map(logs,[prev/'A',prev/'B',seq,out])
axis=next(e for e in map(json.loads,(root/'pilot11a/training.jsonl').read_text().splitlines()) if e['event']=='axis')
assert d['verified',None]['frozen'] and d['eval',1000]['metrics']==a['eval',1000]['metrics']
assert a['config',None]['groups']==d['config',None]['groups']
for n in range(1,1001):
    assert d['train',n+1000]['lr']==a['train',n]['lr']
    assert d['train',n+1000]['paired']==c['train',n]['paired']
bench={e['model']:e for e in events(out) if e['event']=='inference'}
steps=[0,100,250,500,1000]
models=[('P13-A',a,0),('P13-B',b,0),('P14',c,0),('P15',d,1000)]
print(f"""# Pilot 15 | {out.name}

P15 loaded the step-1,000 P13-A readout from job 57086898. Its fixed-panel predictions were evaluated with the same readout path and all five logged metrics matched at the boundary. The original checkpoint contained only weights. P15 restarted AdamW moments, the 200-step warmup, linear decay and seed-0 dropout stream. Dropout was disabled during warmup. Peak weight and bias learning rates were 4e-4 and 2e-4, with decay 1e-6 on weights only, epsilon 1e-8 and clipping at 1. All 1,000 step learning rates matched P13-A. Both P14 and P15 replayed the original 8,000 window draws including 3,990 stage pairs. An uninterrupted run would have different optimizer history, sampling and RNG state.

Only the 1,937,281 readout parameters trained. The original frozen parameters passed version and fingerprint checks. Validation used the 64-window panel and 610 developmental fold-4 windows (1,228 peak-type observations). No routing swaps apply to P15.

![Loss curves](pilot15/loss.png)""")
table('Fixed panel','Model','Cumulative step','Log Pearson','Per-cell','Specificity','Validation ATAC','Training ATAC')
def panel(name,step,e):
    row(name,step,*[f"{e['metrics'][k]:.10g}" if k in e['metrics'] else '-' for k in
                    ['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss']])
for name,log,offset in models:
    for i in steps:
        panel(name,i+(1000 if name in ('P14','P15') else 0),log['eval',i+offset])
panel('Axis-Contrast',4000,axis)
table('Developmental validation','Model','Log2FC Pearson','Direction accuracy','OLS slope')
y=pd.read_csv(root/'pilot10/peaks.tsv',sep='\t').logFC.to_numpy()
for name,folder,k in [('P13-A',prev,'P13A'),('P13-B',prev,'P13B'),('P14',seq,'P14'),('P15',out,'P15'),('Axis-Contrast',root/'pilot10','Contrast')]:
    x=pd.read_csv(folder/'fc.tsv',sep='\t')[k].to_numpy()
    assert len(x)==len(y)==1228 and np.isfinite(x).all()
    with np.load(folder/'totals.npz') as z:
        assert z['windows']==610
    row(name,*[f'{v:.9f}' for v in [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]])
table('Objective interval means','Model','Phase steps','ATAC','Scaled stage','Total','Raw KL per paired draw')
for name,log,offset in models:
    for lo,hi in zip(steps,steps[1:]):
        group=[log['train',i+offset] for i in range(lo+1,hi+1)]
        raw=sum(e['paired']*(e['raw_kl'] or 0) for e in group)/sum(e['paired'] for e in group)
        row(name,f'{lo+1}-{hi}',*[f'{np.mean([e[k] for e in group]):.10g}' for k in ['atac','stage','total']],f'{raw:.8g}')
table('Single L40S resources','Model','Phase trainable','Phase steps/s','Train peak GiB','Cumulative training GPU s','Inference mean ms','Median ms','Inference peak GiB')
for name,log,_ in [*models,('Axis-Contrast',None,0)]:
    e=bench[name]
    assert e['windows']==64
    if log:
        t=log['trained',None]
        cfg=log['config',None]
        count=cfg['params'] if 'params' in cfg else cfg['readout']+cfg.get('adapter',0)
        cum=t['train_seconds']+(a['trained',None]['train_seconds'] if name in ('P14','P15') else 0)
        perf=[count,round(1000/t['train_seconds'],3),round(t['peak'],3),round(cum,3)]
    else:
        perf=['-']*4
    row(name,*perf,*[round(e[k],3) for k in ['mean_ms','median_ms','peak']])
print(f"""
Cumulative training time includes P13-A once for each two-phase path. The phase rate uses the synchronized training loop (eight windows per optimizer step). Per-model end-to-end GPU totals for P13-A and P13-B are unavailable because extraction and developmental evaluation were shared. Axis-Contrast training costs are unavailable. The official model was selected on this validation metric.

Inference used the same L40S, 524,288 bp input, one forward strand, 64 cells, BF16 autocast, five warmups and 64 fixed validation windows with CUDA synchronization. Includes backbone and readout, excludes input transfer and scoring. Training peaks exclude feature extraction and evaluation.

P15 used {d['done',None]['gpu_hours']:.4f} GPU-hours through evaluation and {d['complete',None]['gpu_hours']:.4f} including the five-model benchmark. Developmental evaluation took {d['done',None]['developmental_s']:.2f} seconds and peaked at {d['done',None]['peak']:.3f} GiB. P14 used {c['done',None]['gpu_hours']:.4f} GPU-hours through evaluation, including 40 routing swaps.
""")
fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
for (name,log,offset),color,style in zip(models,['#446782','#cb8020','#7f4cbb','#008676'],['-','--','-','--']):
    shift=1000 if name in ('P14','P15') else 0
    for ax,k,title in zip(axes[0],['train_loss','val_loss'],['Fixed training ATAC','Validation ATAC']):
        vals=np.array([log['eval',i+offset]['metrics'][k] for i in steps])
        ax.plot(np.array(steps)+shift,vals*1e6,marker='o',linestyle=style,color=color,label=name,ms=4)
        ax.set_title(title+' (1e-6)')
        ax.ticklabel_format(useOffset=False,axis='y')
    for ax,k,title in zip(axes[1],['atac','stage'],['Sampled ATAC','Scaled stage loss']):
        vals=np.array([log['train',i+offset][k] for i in range(1,1001)])
        ax.plot(np.arange(50,1001,50)+shift,vals.reshape(-1,50).mean(1)*1e6,color=color,linestyle=style,label=name)
        ax.set_title(title+' (1e-6), 50-step means')
for ax in axes.flat:
    ax.axvline(1000,color='gray',lw=.8,ls=':')
    ax.set_xlabel('Cumulative optimizer steps')
    ax.grid(alpha=.17)
    ax.spines[['top','right']].set_visible(False)
axes[0,0].legend(ncol=2,fontsize=9)
fig.savefig(here/'loss.png',dpi=160)
