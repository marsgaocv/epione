"""Report saved Pilot 4, 7 and 8 results from the pilot directory."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

jobs = {4:56586935, 7:56637761, 8:56661118}
roots = {p:Path(f'run-{j}') for p,j in jobs.items()}
steps = [0,100,250,500,1000]
checks = ['0','250','500','1000']
logs, opt, diag, audit, disp = {}, {}, {}, {}, {}


def state(p,n):
    return torch.load(roots[p]/f'ssa-{n}.pt',map_location='cpu',weights_only=True)


def table(title,*cols):
    print(f'\n## {title}\n')
    row(*cols)
    row(*['---']*len(cols))


def row(*args):
    print('| '+' | '.join(map(str,args))+' |')


def fmt(v):
    return 'NA' if v is None or v=='' else f'{float(v):.5g}'


initial=state(7,0)
for p,root in roots.items():
    logs[p] = {(r['event'],r.get('step')):r for r in map(json.loads,(root/'metrics.jsonl').read_text().splitlines())}
    for f in ['windows.tsv','cell_indices.npy','training_cells.npy']:
        assert (root/f).read_bytes()==(roots[7]/f).read_bytes()
    assert logs[p]['verified',None]['readout_unchanged']
    assert logs[p]['verified',None]['draws']==8000
    assert logs[p]['FiLM' if p==7 else 'B-SSA',None]['scale']==4.002770972681434
    if p!=4:
        diag[p]=json.loads((root/'diagnosis.json').read_text())
        audit[p]=json.loads((root/'audit.json').read_text())
        with (root/'optimizer.csv').open() as stream:
            opt[p]={(int(r['step']),r['tensor']):r for r in csv.DictReader(stream)}
        assert len(opt[p])==45
        for s in checks:
            a=audit[p][s]
            assert a['max_replay_error']==0 and a['delta']==diag[p][s]['delta']
            if p==8:
                assert a['jaccard']==1 and all(v['diff_rms']==0 for v in a['stages'].values())
    for n in steps:
        st=state(p,n)
        for k,v in st.items():
            d=(v.double()-initial[k].double()).square().mean().sqrt().item()
            disp[p,n,k]=d
            assert math.isfinite(d) and (n or d==0)
            if p!=4:
                r=opt[p][n,k]
                assert float(r['epsilon'])==(1e-8 if k=='alpha' else 1e-12)
                assert math.isclose(float(r['displacement_rms']),d,rel_tol=1e-10)
            if p!=7 and k.startswith(('cell.', 'gamma.')):
                assert d==0
        if p==8:
            assert logs[p]['gamma',n]['rms']==0 and logs[p]['ssa',n]['jaccard']==1
for event,key in [('baseline','metrics'),('sampling','readout_hash'),('frozen_verified','fingerprint')]:
    assert all(logs[p][event,None][key]==logs[7][event,None][key] for p in jobs)

print("""# Pilot 8 versus frozen ACESO, Pilot 4 and Pilot 7

Pilot 8 uses the Pilot 7 initialization, scale and optimizer with the Pilot 4 DNA-only query. Frozen readout weights, windows, validation cells and 8,000 training draws matched across jobs. The cell projection and FiLM parameters remain in the Pilot 8 state for exact initialization checks. They have no gradient, AdamW state, update or displacement. Six tensors are active.

![Matched losses](pilot8-loss.png)
""")
keys=['val_pearson_log','val_pearson_per_cell','val_spec_r','train_loss','val_loss']
table('Fixed-panel scores','Step','Pilot','Log Pearson','Per-cell Pearson','Specificity r','Train loss','Validation loss','Gate','Cross-cell Jaccard')
base=logs[8]['baseline',None]['metrics']
row('NA','Frozen',*[f'{base[k]:.11g}' for k in keys],'NA','NA')
for n in steps:
    for p in jobs:
        e=logs[p]['ssa',n]
        row(n,p,*[f"{e['metrics'][k]:.11g}" for k in keys],fmt(e['alpha']),fmt(e['jaccard']))
table('Final differences, Pilot 8 minus reference','Reference',*keys)
for p in [4,7]:
    row(p,*[fmt(logs[8]['ssa',1000]['metrics'][k]-logs[p]['ssa',1000]['metrics'][k]) for k in keys])

fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
table('Runtime and stability','Pilot','Job','ms per step','Through evaluation (s)','Peak GiB','Sampled loss min','Sampled loss max')
for p,color in zip(jobs,['#68668a','#b5461a','#007b73']):
    log=logs[p]
    x=list(range(25,1001,25))
    losses=[log['train',n]['loss'] for n in x]
    assert all(map(math.isfinite,losses))
    row(p,jobs[p],fmt(1000*log['ssa',1000]['mean_step_s']),fmt(log['done',None]['seconds']),
        fmt(log['done',None]['peak_gib']),fmt(min(losses)),fmt(max(losses)))
    for ax,k in zip(axs,['train_loss','val_loss',None]):
        if k:
            ys=[(log['ssa',n]['metrics'][k]-base[k])*1e9 for n in steps]
            ax.plot(steps,ys,'o-',color=color,label=f'Pilot {p}',markersize=4)
        else:
            ax.plot(x,losses,color=color,label=f'Pilot {p}',lw=1.4)
for ax,title in zip(axs,['Fixed training panel','Fixed validation panel','Training batch every 25 steps']):
    ax.set_title(title)
    ax.set_xlabel('Optimizer step')
    ax.grid(alpha=.18)
    if ax!=axs[2]:
        ax.axhline(0,color='#383838',ls='--',label='Frozen ACESO',lw=1)
        ax.set_ylabel('Loss change from frozen × 1e9')
    else:
        ax.ticklabel_format(style='sci',axis='y',scilimits=(0,0))
axs[0].legend(fontsize=8)
fig.savefig('pilot8-loss.png',dpi=150)
print('\nOptimizer values are paired P7 / P8. Gradients are clipped, root is bias-corrected sqrt(v_hat), and update includes weight decay. All except ratios are RMS. P4 has checkpoint displacements only. Step 0 precedes the first update. NA indicates unavailable or inactive quantities.')
for n in steps:
    table(f'AdamW step {n}','Tensor','Gradient','Root','Root / epsilon','Actual update','Displacement','P4 displacement')
    for k in initial:
        row(k,*[' / '.join(fmt(opt[p][n,k][field]) for p in [7,8]) for field in
               ['gradient_rms','sqrt_vhat_rms','sqrt_vhat_rms_over_eps','update_rms','displacement_rms']],fmt(disp.get((4,n,k))))
table('Routing scores and query norms, P7 / P8','Measure',*checks)
for k in diag[7]['0']['stats']:
    row(k,*[' / '.join(fmt(diag[p][s]['stats'].get(k)) for p in (7,8)) for s in checks])
table('Gamma RMS, P7 / P8','Pilot',*steps)
for p in [7,8]:
    row(p,*[fmt(logs[p]['gamma',n]['rms']) for n in steps])
table('Permutation, P7 / P8','Measure',*checks)
for k in ['jaccard','identical_sets',*audit[7]['0']['delta']]:
    row(k,*[' / '.join(fmt(audit[p][s].get(k,audit[p][s]['delta'].get(k))) for p in (7,8)) for s in checks])
print('\nPermutation changes SSA embeddings only. Metric differences are shuffled minus original. Token attention is aligned by genomic position. Relative RMS divides by original RMS. Cosine uses flattened pairs. Zero-norm corrections have undefined relative RMS and cosine.')
for key in ['diff_rms','relative','cosine']:
    table(f'{key}, P7 / P8','Stage',*checks)
    for stage in audit[7]['0']['stages']:
        def value(p,s):
            v=audit[p][s]['stages'][stage][key]
            return 'NA' if v is None else f'{v:.10g}'
        row(stage,*[' / '.join(value(p,s) for p in (7,8)) for s in checks])
