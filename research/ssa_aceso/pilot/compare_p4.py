"""Build the four-way comparison from existing measurements only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

jobs = [56574081, 56583157, 56586935]
runs = [Path(f'run-{job}') for job in jobs]
logs = [list(map(json.loads, (path/'metrics.jsonl').read_text().splitlines())) for path in runs]
def event(i, key):
    return next(x for x in logs[i] if x['event'] == key)

for file in ['windows.tsv', 'cell_indices.npy', 'training_cells.npy']:
    assert len({(p/file).read_bytes() for p in runs}) == 1
assert len({event(i,'frozen_verified')['fingerprint'] for i in range(3)}) == 1
assert event(2,'B-SSA')['scale'] == event(1,'calibration')['scale']
assert event(2,'B-SSA_verified')['cell_projection_unchanged']
base = event(2,'baseline')['metrics']
ck = [[r for r in log if r['event']=='ssa'] for log in logs]
for i,rows in enumerate(ck):
    assert event(i,'baseline')['metrics']==rows[0]['metrics']==base
    assert [r['step'] for r in rows]==[0,100,250,500,1000]
assert all(r['jaccard']==1 for r in ck[2])
fig,axes = plt.subplots(1,2,figsize=(11.5,4.25))
fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.25,wspace=.25)
labels=['Pilot 2','Pilot 3','Pilot 4 · B-SSA']
for ax,key,title in zip(axes,['train_loss','val_loss'],['Fixed training examples','Validation']):
    ax.axhline(0,color='#57626e',ls='--',label='Frozen ACESO',lw=1.5)
    for rows,label,color,marker in zip(ck,labels,['#3666b2','#d87916','#007767'],['o','s','^']):
        ax.plot([r['step'] for r in rows],[(r['metrics'][key]-base[key])*1e9 for r in rows],
                marker=marker,ms=6,lw=2,label=label,color=color,markerfacecolor='white')
    ax.set_xticks([0,100,250,500,750,1000])
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='y',color='#dde2e6',linewidth=.7)
    ax.set_xlabel('Optimizer step')
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Loss change from frozen ACESO (× 10⁻⁹)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.savefig('pilot4-loss.png',dpi=175)
print('# B-SSA Pilot 4 comparison\n')
print('Frozen ACESO was scored once per job on the same cached examples. All three frozen baselines matched. Pilot 4 uses the fixed Pilot 3 scale and a DNA-only SSA query. The readout remains cell-conditioned.\n')
print('![Loss changes from frozen ACESO](pilot4-loss.png)\n')
print('| Step | Model | Log Pearson | Per-cell Pearson | Specificity r | Validation loss | Training loss | Gate | Top-4 Jaccard |')
print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
def row(step,label,m,gate='—',overlap='—'):
    print(f"| {step} | {label} | {m['val_pearson_log']:.9f} | {m['val_pearson_per_cell']:.9f} | {m['val_spec_r']:.9f} | {m['val_loss']:.12f} | {m['train_loss']:.12f} | {gate} | {overlap} |")
row('—','Frozen ACESO',base)
for group in zip(*ck):
    for label,r in zip(labels,group):
        row(r['step'],label,r['metrics'],round(r['alpha'],8),round(r['jaccard'],6))
print('\n| Model | Cached baseline evaluation (s) | Seconds per update | Seconds through step 1000 evaluation | Peak GiB |')
print('|---|---:|---:|---:|---:|')
for i,label in enumerate(labels):
    last=ck[i][-1]
    print(f"| {label} | {event(i,'baseline')['eval_s']:.2f} | {last['mean_step_s']:.5f} | {last['seconds']:.2f} | {event(i,'done')['peak_gib']:.3f} |")
print('\nTimes through the final evaluation include startup, extraction, smoke checks and cached baseline scoring. Later diagnostics and queue time are excluded. Loss curves compare the same fixed examples at every checkpoint. Lower is better.\n')
print('Jobs 56574081, 56583157 and 56586935 used identical manifests, per-epoch training samples and frozen backbone digests. Pilot 4 verified its seed-zero initialization against Pilot 3. For replay, set net.dna_only to True and net.query_scale to 4.002770972681434.')
