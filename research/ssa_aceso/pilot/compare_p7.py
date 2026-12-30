"""Compare recorded Pilot 6 and Pilot 7 measurements. Run in the pilot directory."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(job, audit_job):
    events = [json.loads(s) for s in Path(f'metrics-{job}.jsonl').read_text().splitlines()]
    log = {(e['event'], e.get('step')): e for e in events}
    diag = json.loads(Path(f'diagnostic-{job}.json').read_text())
    audit = json.loads(Path(f'audit-{audit_job}.json').read_text())
    with open(f'optimizer-{job}.csv') as stream:
        opt = {(int(r['step']),r['tensor']): r for r in csv.DictReader(stream)}
    assert len(opt)==45 and len(audit)==len(diag)==4
    for step, row in audit.items():
        assert row['max_replay_error'] < 1e-7
        assert row['original']==diag[step]['original'] and row['delta']==diag[step]['delta']
        assert max(map(abs,diag[step]['replay_errors'].values())) < 1e-7
    return log, diag, audit, opt


runs = [read(56634250,56635420), read(56637761,56637761)]
steps = [0,100,250,500,1000]
checks = ['0','250','500','1000']
for event,field in [('frozen_verified','fingerprint'),('sampling','readout_hash'),
                    ('baseline','metrics'),('FiLM','scale')]:
    assert runs[0][0][event,None][field]==runs[1][0][event,None][field]
assert runs[0][2]['0']==runs[1][2]['0']
for i,(log,diag,audit,opt) in enumerate(runs):
    for (step,name),r in opt.items():
        assert float(r['epsilon'])==(1e-12 if name.startswith('gamma.') or (i and name!='alpha') else 1e-8)
        assert all(math.isfinite(float(v)) for k,v in r.items() if k!='tensor' and v)
    assert log['diagnostics_done',None]['identical_draws']
    assert log['verified',None]['readout_unchanged']


def fmt(x):
    return 'NA' if x is None or x=='' else f'{float(x):.6g}'


def pair(fn):
    return ' / '.join(fmt(fn(*run)) for run in runs)


def table(title, columns):
    print('\n## '+title+'\n')
    print('| '+' | '.join(columns)+' |')
    print('|'+'---|'*len(columns))


def row(*cells):
    print('| '+' | '.join(map(str,cells))+' |')


print("""# Pilot 7 compared with Pilot 6

Paired values are **Pilot 6 / Pilot 7**. Jobs 56634250 and 56637761, with Pilot 6 sensitivity from job 56635420. Pilot 7 changes epsilon from 1e-8 to 1e-12 for pooling, DNA query, cell query, key, value and output. Gamma stays at 1e-12 and the gate at 1e-8. Both runs used the same initialized weights, seed, windows, frozen model, 8,000 training window draws and fixed validation panel.

![Loss curves](pilot7-loss.png)
""")
table('Fixed-panel predictions', ['Step','Log Pearson','Per-cell Pearson','Specificity r','Training loss','Validation loss'])
for n in steps:
    row(n,*[' / '.join(f"{r[0]['ssa',n]['metrics'][key]:.10g}" for r in runs) for key in
            ['val_pearson_log','val_pearson_per_cell','val_spec_r','train_loss','val_loss']])
table('Conditioning', ['Step','Gate','Cross-cell Top-4 Jaccard','Gamma mean absolute','Gamma RMS','Gamma cell SD'])
for n in steps:
    row(n,*[pair(lambda log,*_:log[event,n][key]) for event,key in
            [('ssa','alpha'),('ssa','jaccard'),('gamma','mean_abs'),('gamma','rms'),('gamma','cell_sd')]])
table('Timing and stability', ['Pilot','Mean s/step','Through training and eval (s)','Through routing diagnostics (s)','Peak GiB before audit','Min sampled loss','Max sampled loss'])
fig,axs=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for i,(log,*_) in enumerate(runs):
    x=list(range(25,1001,25))
    losses=[log['train',n]['loss'] for n in x]
    assert all(math.isfinite(v) for v in losses)
    row(i+6,*map(fmt,[log['ssa',1000]['mean_step_s'],log['done',None]['seconds'],
                     log['diagnostics_done',None]['seconds'],log['done',None]['peak_gib'],min(losses),max(losses)]))
    for ax,key in zip(axs,['train_loss','val_loss',None]):
        ax.plot(steps if key else x,[log['ssa',n]['metrics'][key] for n in steps] if key else losses,
                label=f'Pilot {i+6}',marker='o' if key else None, color=['#246499','#b34618'][i],lw=1.7)
for ax,title in zip(axs,['Fixed training panel','Fixed validation panel','Sampled training batch every 25 steps']):
    ax.set_title(title,fontsize=11)
    ax.set_xlabel('Optimizer step')
    ax.grid(alpha=.18)
    ax.ticklabel_format(style='sci',axis='y',scilimits=(0,0),useOffset=False)
axs[0].legend()
fig.savefig('pilot7-loss.png',dpi=160)
print('\nLoss samples are individual training batches. Fixed panels are evaluated at five checkpoints. Times above exclude the separate layer audit for comparability.')
print('\nOptimizer values are tensor RMS except the ratio. Gradients follow clipping. Root is the bias-corrected square root of the AdamW second moment. Updates compare parameters immediately before and after each step, including decay. Displacement is relative to initialization. Step 0 uses the first pre-update gradient and has no moments.')
for n in steps:
    table(f'AdamW at step {n}', ['Tensor','Gradient','Root','Root / epsilon','Actual update','Displacement'])
    for step,name in runs[0][3]:
        if step==n:
            row(name,*[pair(lambda l,d,a,o:o[n,name][k]) for k in
                       ['gradient_rms','sqrt_vhat_rms','sqrt_vhat_rms_over_eps','update_rms','displacement_rms']])
table('Query and routing decomposition',['Quantity']+checks)
for key in runs[0][1]['0']['stats']:
    row(key,*[pair(lambda l,d,*_:d[s]['stats'][key]) for s in checks])
print('\nScore SDs use the candidate chunk axis unless across cells. Centered SD removes each query’s candidate mean before measuring across cells. DNA and cell matches use isolated terms. Interaction is the FiLM term. Margin compares ranks four and five.')
table('SSA-only permutation, shuffled minus original',['Quantity']+checks)
for k in ['jaccard','identical_sets','max_replay_error']:
    row(k,*[pair(lambda l,d,a,o:a[s][k]) for s in checks])
for k in runs[0][2]['0']['delta']:
    row(k,*[pair(lambda l,d,a,o:a[s]['delta'][k]) for s in checks])
print('\nPaired Jaccard compares each query with its permuted counterpart. Token attention is aligned over 6,144 genomic positions per head, with zeros outside selected chunks. Top-4 uses a binary mask. Delta is the gated contribution after readout. Relative differences use original RMS. Cosines flatten all validation windows. NA indicates zero original norm.')
for key,title in [('diff_rms','Absolute RMS difference'),('relative','Relative RMS difference (%)'),('cosine','Cosine similarity')]:
    table(title,['Stage']+checks)
    for stage in 'query route top4 gist_attention token_attention gist detail retrieved projected gated delta logits predictions'.split():
        def value(s,l,d,a,o):
            v=a[s]['stages'][stage][key]
            return v*100 if key=='relative' and v is not None else v
        row(stage,*[' / '.join(f'{value(s,*r):.10f}' if key=='cosine' and value(s,*r) is not None else fmt(value(s,*r)) for r in runs) for s in checks])
