"""Report one verified Pilot 19 run."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

job = Path(sys.argv[1])
old = job.parent/'run-57150432'
log = list(map(json.loads,(job/'metrics.jsonl').read_text().splitlines()))
assert log[-1]['event']=='verified' and log[-1]['unchanged']
def events(lines,kind):
    return {e['method']:e for e in lines if e['event']==kind}

a,t,v = [events(log,k) for k in ('audit','timing','validation')]
prior = events(map(json.loads,(old/'metrics.jsonl').read_text().splitlines()),'validation')
fc,archive = [pd.read_csv(d/'fc.tsv',sep='\t') for d in (job,old)]
assert list(a)==list(t)==list(v)==list(fc) and len(t)==6
y = pd.read_csv(Path(__file__).resolve().parent.parent/'pilot10/peaks.tsv',sep='\t').logFC
assert len(y)==len(fc)==1228 and np.load(job/'totals.npz')['windows']==610

def row(*items):
    print('| '+' | '.join(map(str,items))+' |')

def header(*items):
    print()
    row(*items)
    row(*['---']*len(items))

print('# Pilot 19 — Training-free attention ablations')
print(f"\n{job.name}, {log[0]['gpu']}, {log[-1]['seconds']/3600:.3f} GPU-hours through verification. "
      'Frozen ACESO step 14,500, BF16 autocast, 524,288 bp, batch one. '
      'All nine layers use the indicated method. Each sparse query uses 512 of 4,096 full-resolution tokens.')
print('\nFive warmups and 64 synchronized CUDA measurements per method. End-to-end latency covers GPU input through final predictions. '
      'Separate instrumented passes measure attention after rotary encoding through aggregation, including pooling, routing and gathering when performed. '
      'Inclusive time adds bias construction and pair updates. Disabled retains both and returns zero in place of MHA.')
header('Method','E2E ms','SD','Windows/s','vs Fused','Core ms','Bias ms','Pair ms','Inclusive ms','Allocated/reserved GiB')
for name,e in t.items():
    ms = e['ms']
    row(name,f'{ms:.2f}',f"{e['sd']:.2f}",f'{1000/ms:.3f}',f"{t['Fused']['ms']/ms:.4f}",
        *[f'{x:.3f}' for x in e['parts']],f"{sum(e['parts']):.3f}",' / '.join(f'{x:.3f}' for x in e['memory']))
print('\nNoGist replays only SSA indices for the same strand, window and layer. '
      f"With the source SSA pass included, both passes sum to {t['SSA']['ms']+t['NoGist']['ms']:.2f} ms per window. "
      'The timing panel holds up to 18 MiB of indices during SSA and replay. '
      'Random draws eight distinct chunks per head and query block using a generator seeded by sample index. '
      'Local uses a 512-token sliding window with ties resolved left and windows shifted inward at edges.')
print('\nStandard validation uses 64 fixed windows and 64 cells. Pilot 10 developmental evaluation uses 610 fold-4 windows, '
      'both orientations and 1,228 peaks. Fused developmental totals come from job 57150432.')
header('Method','Log r','Per-cell r','Spec r','Loss','Log2FC r','Direction','OLS')
for name,e in v.items():
    x,m = fc[name],e['metrics']
    row(name,*[f'{m[k]:.8f}' for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r')],
        f"{m['val_loss']:.10f}",f'{np.corrcoef(x,y)[0,1]:.7f}',
        f'{np.mean(np.sign(x)==np.sign(y)):.2%}',f'{np.polyfit(y,x,1)[0]:.7f}')
print('\nRelative L2 error (%) against Fused Dense after complete Transformer blocks and Softplus, pooled across standard windows.')
header('Method',*range(1,10),'Prediction')
for name,e in v.items():
    row(name,*[f'{100*x:.4f}' for x in e['rel']])
print('\nThe preflight verified zero attention output and unchanged FFN inputs for Disabled, '
      'and bitwise equality with the Pilot 18 SSA kernel on the first window in all nine layers.')
for name,e in a.items():
    if e['reference_errors']:
        print(f"\n{name} maximum sampled relative L2 against explicit attention {max(e['reference_errors']):.3g}.")
for name,prev in [('Fused','Fused'),('SSA','SSA12.5')]:
    diff = max(abs(x-prior[prev]['metrics'][k]) for k,x in v[name]['metrics'].items())
    print(f'\n{name} maximum change from Pilot 18 across standard metrics {diff:.3g}, across log2FC values {abs(fc[name]-archive[prev]).max():.3g}.')
