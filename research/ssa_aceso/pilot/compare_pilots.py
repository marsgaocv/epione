"""Verify the two completed runs and plot matched losses and sampled minibatch losses."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

jobs = [56568719, 56574081]
a,b = [Path(f'run-{j}') for j in jobs]
assert (a/'windows.tsv').read_bytes() == (b/'windows.tsv').read_bytes()
assert np.array_equal(np.load(a/'cell_indices.npy'), np.load(b/'cell_indices.npy'))
states = [torch.load(d/'ssa-0.pt', map_location='cpu', weights_only=True) for d in (a,b)]
assert states[0].keys() == states[1].keys()
assert all(torch.equal(x, states[1][k]) for k,x in states[0].items())
draws = np.load(b/'training_cells.npy')
changes = 0
for epoch, cells in enumerate(draws):
    order = np.random.default_rng((0,epoch)).permutation(256)
    size = min(256,8000-epoch*256)
    assert np.all(cells[order[size:]] == -1)
    for i in order[:size]:
        expected = np.random.default_rng((0,epoch,int(i))).choice(43123,64,replace=True)
        np.testing.assert_array_equal(cells[i],expected)
        if epoch:
            assert not np.array_equal(cells[i],draws[epoch-1,i])
            changes += 1
assert changes == 7744
print('Identical manifests and initialization. Verified all 8000 draws and',changes,'changes.')
runs = [list(map(json.loads,(d/'metrics.jsonl').read_text().splitlines())) for d in (a,b)]
def event(rows,name):
    return next(r for r in rows if r['event']==name)
assert event(runs[0],'frozen_verified')['fingerprint']==event(runs[1],'frozen_verified')['fingerprint']
assert event(runs[0],'baseline')['metrics']==event(runs[1],'baseline')['metrics']
fig,axes = plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
tables=[]
for j,rows in enumerate(runs):
    assert rows[-1]['event']=='done'
    ck=[r for r in rows if r['event']=='ssa']
    assert [r['step'] for r in ck]==[0,100,250,500,1000]
    tables.append(ck)
    batches=[r for r in rows if r['event']=='train']
    label=['Pilot 1 · fixed','Pilot 2 · resampled'][j]
    style=dict(label=label,color=['#215c9e','#b74719'][j],lw=1.8,marker=['o','s'][j],ms=4)
    for ax,key in zip(axes,['train_loss','val_loss']):
        ax.plot([r['step'] for r in ck],[r['metrics'][key]*1e6 for r in ck],**style)
    axes[2].plot([r['step'] for r in batches],[r['loss']*1e6 for r in batches],**style)
for ax,title in zip(axes,['Fixed training examples','Fixed validation examples','Training batches · every 25 steps']):
    ax.set_title(title,loc='left',fontsize=11,fontweight='bold')
    ax.set_xlabel('Optimizer step')
    ax.set_ylabel('Loss × 10⁶')
    ax.ticklabel_format(useOffset=False)
    ax.grid(axis='y',alpha=.25)
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False)
fig.savefig('pilot-loss-curves.png',dpi=170)
assert tables[0][0]['metrics']==tables[1][0]['metrics']
for pair in zip(*tables):
    for r in pair:
        print(r['step'],*(f'{x:.11f}' for x in [*r['metrics'].values(),r['alpha'],r['jaccard']]))
for t in tables:
    print(t[-1]['mean_step_s'],t[-1]['peak_gib'])
