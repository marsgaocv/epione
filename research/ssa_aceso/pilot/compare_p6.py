"""Verify recorded optimizer measurements and compare the four completed runs."""
import csv
import json
import math
import sys
from pathlib import Path
import torch

paths = [Path('run-56583157'),Path('run-56586935'),Path('run-56589307'),Path(sys.argv[1])]
runs = [list(map(json.loads,(p/'metrics.jsonl').read_text().splitlines())) for p in paths]
def events(rows, key):
    return [r for r in rows if r['event']==key]

for name in ('windows.tsv','cell_indices.npy','training_cells.npy'):
    assert len({(p/name).read_bytes() for p in paths})==1
assert len({events(rows,'frozen_verified')[0]['fingerprint'] for rows in runs})==1
assert events(runs[3],'diagnostics_done')[0]['identical_draws']
assert events(runs[2],'FiLM')[0]['scale']==events(runs[3],'FiLM')[0]['scale']
steps=[0,100,250,500,1000]
checkpoints=[events(rows,'ssa') for rows in runs]
assert all([x['step'] for x in ck]==steps for ck in checkpoints)
assert all(ck[0]['metrics']==checkpoints[0][0]['metrics'] for ck in checkpoints)
assert checkpoints[2][0]['jaccard']==checkpoints[3][0]['jaccard']
def state(i,n):
    return torch.load(paths[i]/f'ssa-{n}.pt',map_location='cpu',weights_only=True)
init=state(3,0)
assert all(torch.equal(init[k],v) for k,v in state(2,0).items())
with (paths[3]/'optimizer.csv').open() as f:
    measures=list(csv.DictReader(f))
assert len(measures)==len(init)*len(steps)
print('# Pilot 6 · AdamW epsilon for FiLM\n')
print('Only gamma weight and bias use epsilon 1e-12. Other tensors use 1e-8. Pilot 5 initial tensors, frozen model, fixed evaluation examples and 8,000 training draws matched.\n')
print('|Pilot|Step|Log Pearson|Per-cell Pearson|Specificity|Validation loss|Fixed training loss|Gate|Jaccard|')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for group in zip(*checkpoints):
    for i,row in enumerate(group,3):
        m=row['metrics']
        print(f"|{i}|{row['step']}|{m['val_pearson_log']:.9f}|{m['val_pearson_per_cell']:.9f}|{m['val_spec_r']:.9f}|{m['val_loss']:.12f}|{m['train_loss']:.12f}|{row['alpha']:.8f}|{row['jaccard']:.7f}|")
print('\n|Pilot|Seconds per step|Seconds through final evaluation|Peak GiB|\n|---|---:|---:|---:|')
for i,ck in enumerate(checkpoints):
    print(f"|{i+3}|{ck[-1]['mean_step_s']:.5f}|{ck[-1]['seconds']:.2f}|{events(runs[i],'done')[0]['peak_gib']:.3f}|")
print('\n## Gamma magnitude on matched validation cells\n\n|Pilot|Step|Mean absolute|RMS|Mean cross-cell SD|\n|---|---:|---:|---:|---:|')
for i in (2,3):
    for r in events(runs[i],'gamma'):
        print(f"|{i+3}|{r['step']}|{r['mean_abs']:.6g}|{r['rms']:.6g}|{r['cell_sd']:.6g}|")
print('\n## SSA-only permutation changes\n\nShuffled minus original. Pilot 4 is invariant by construction and was not rerun.\n')
print('|Pilot|Step|Log Pearson|Per-cell Pearson|Specificity|Validation loss|\n|---|---:|---:|---:|---:|---:|')
for i in (0,2,3):
    diag=json.loads((paths[i]/'diagnosis.json').read_text())
    for step,r in diag.items():
        assert max(map(abs,r['replay_errors'].values())) < 1e-7
        print(f'|{i+3}|{step}|'+ '|'.join(f"{r['delta'][key]:+.6g}" for key in ('val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss'))+'|')
print('\n## Parameter displacement from initialization, RMS per element\n')
print('|Tensor|P3|P4|P5|P6|\n|---|---:|---:|---:|---:|')
change=[]
for i in range(4):
    start=state(i,0)
    change.append({k:(v.double()-start[k].double()).square().mean().sqrt().item() for k,v in state(i,1000).items()})
for k in init:
    print('|'+k+'|'+'|'.join(f'{c[k]:.5g}' if k in c else '—' for c in change)+'|')
print('\n## Pilot 6 optimizer measurements\n')
print('Gradients are those used by AdamW after accumulation and clipping. Step zero uses the first pre-update gradient. Bias correction is undefined before update 1. Subsequent rows describe the update ending at the indicated step. Each moment entry is the tensor RMS of elementwise sqrt(v_hat). Update RMS includes weight decay. Displacement is measured against initialization. Earlier runs did not record optimizer moments or individual updates.\n')
for n in steps:
    final=state(3,n)
    subset=[r for r in measures if int(r['step'])==n]
    assert set(r['tensor'] for r in subset)==set(init)
    print(f'### Step {n}\n\n|Tensor|Gradient RMS|sqrt(v_hat) RMS|Ratio to epsilon|Update RMS|Displacement RMS|Displacement L2|\n|---|---:|---:|---:|---:|---:|---:|')
    for r in subset:
        k=r['tensor']
        eps=float(r['epsilon'])
        assert eps==(1e-12 if k.startswith('gamma.') else 1e-8)
        if n:
            assert math.isclose(float(r['sqrt_vhat_rms'])/eps,float(r['sqrt_vhat_rms_over_eps']))
        diff=final[k].double()-init[k].double()
        assert math.isclose(diff.norm().item(),float(r['displacement_l2']),rel_tol=1e-8)
        assert math.isclose(diff.square().mean().sqrt().item(),float(r['displacement_rms']),rel_tol=1e-8)
        print('|'+k+'|'+'|'.join(f'{float(x):.6g}' if x else '—' for x in list(r.values())[3:])+'|')
    print()
