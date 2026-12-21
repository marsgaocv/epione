"""Build the four-way comparison from existing measurements only."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

jobs = [56574081, 56583157, 56586935, int(Path(sys.argv[1]).name.split('-')[1])]
runs = [Path(f'run-{job}') for job in jobs]
logs = [list(map(json.loads, (path/'metrics.jsonl').read_text().splitlines())) for path in runs]
def event(i, key):
    return next(x for x in logs[i] if x['event'] == key)

for file in ['windows.tsv', 'cell_indices.npy', 'training_cells.npy']:
    assert len({(p/file).read_bytes() for p in runs}) == 1
assert len({event(i,'frozen_verified')['fingerprint'] for i in range(4)}) == 1
assert event(2,'B-SSA')['scale'] == event(1,'calibration')['scale']
assert event(2,'B-SSA_verified')['cell_projection_unchanged']
assert event(3,'FiLM')['scale']==event(1,'calibration')['scale']
assert event(3,'diagnostics_done')['identical_draws']
base = event(2,'baseline')['metrics']
ck = [[r for r in log if r['event']=='ssa'] for log in logs]
for i,rows in enumerate(ck):
    assert event(i,'baseline')['metrics']==rows[0]['metrics']==base
    assert [r['step'] for r in rows]==[0,100,250,500,1000]
assert all(r['jaccard']==1 for r in ck[2])
fig,axes = plt.subplots(1,2,figsize=(11.5,4.25))
fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.25,wspace=.25)
labels=['Pilot 2','Pilot 3','Pilot 4 · B-SSA','Pilot 5 · FiLM']
for ax,key,title in zip(axes,['train_loss','val_loss'],['Fixed training examples','Validation']):
    ax.axhline(0,color='#57626e',ls='--',label='Frozen ACESO',lw=1.5)
    for rows,label,color,marker in zip(ck,labels,['#3666b2','#d87916','#007767','#9a3588'],['o','s','^','D']):
        ax.plot([r['step'] for r in rows],[(r['metrics'][key]-base[key])*1e9 for r in rows],
                marker=marker,ms=5,lw=1.5,label=label,color=color,markerfacecolor='white')
    ax.set_xticks([0,100,250,500,750,1000])
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='y',color='#dde2e6',linewidth=.7)
    ax.set_xlabel('Optimizer step')
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Loss change from frozen ACESO (× 10⁻⁹)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.savefig(runs[3]/'pilot5-loss.png',dpi=175)
print('# FiLM Pilot 5 comparison\n')
print('Frozen ACESO was scored once per job on the same cached examples. All four frozen baselines matched. Pilot 5 used the fixed Pilot 3 scale with a zero-initialized FiLM projection. The readout remained cell-conditioned.\n')
print('![Loss changes from frozen ACESO](pilot5-loss.png)\n')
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
print('Training draws, frozen model digests and evaluation manifests matched across all runs. Pilot 5 replay requires SSA(film=True) and query_scale = 4.002770972681434.\n')
print('## FiLM on fixed validation examples\n')
print('|Step|Mean absolute gamma|RMS gamma|Mean within-window SD across cells|')
print('|---:|---:|---:|---:|')
for row in logs[3]:
    if row['event']=='gamma':
        print('| {step} | {mean_abs:.7g} | {rms:.7g} | {cell_sd:.7g} |'.format(**row))
diags={i:json.loads((runs[i]/'diagnosis.json').read_text()) for i in (1,3)}
diags[0]=json.loads(Path('diagnostic-56579935.json').read_text())
print('\n## Cell permutation within the SSA branch\n')
print('Changes equal shuffled minus original. Pilot 4 is invariant by construction and was not rerun.\n')
print('|Step|Pilot|Log Pearson|Per-cell Pearson|Specificity r|Validation loss|')
print('|---:|---|---:|---:|---:|---:|')
for step in ['0','250','500','1000']:
    for i in (0,1,3):
        d=diags[i][step]['delta']
        print(f'| {step} | {i+2} | '+ ' | '.join(f'{d[k]:+.6g}' for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss'))+' |')
print('\n## Pilot 5 routing\n')
print('DNA-only and cell-only scores exclude the interaction. Centered cross-cell SD includes both the additive and interaction terms. The rank reversal fraction compares the fourth and fifth candidates of one cell under another cell’s scores.\n')
fields=['qdna','qcell','cos_combined','cos_cell','sd_dna','sd_cell','sd_interaction','sd_centered','margin','reversal','dna_match','cell_match','cell']
print('| Step | '+' | '.join(fields)+' |')
print('|---:|'+'---:|'*len(fields))
for step,r in diags[3].items():
    print(f'| {step} | '+' | '.join(f"{r['stats'][key]:.6g}" for key in fields)+' |')
