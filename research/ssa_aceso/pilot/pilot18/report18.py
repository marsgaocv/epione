"""Generate the Pilot 18 tables from a completed run directory."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

job = Path(sys.argv[1])
panel = Path(__file__).resolve().parent.parent/'pilot10'
records = list(map(json.loads,(job/'metrics.jsonl').read_text().splitlines()))
assert records[-1]['event']=='verified' and records[-1]['unchanged']
timing, val = [{e['method']:e for e in records if e['event']==k}
               for k in ('timing','validation')]
fc = pd.read_csv(job/'fc.tsv',sep='\t')
y = pd.read_csv(panel/'peaks.tsv',sep='\t').logFC.to_numpy()
assert list(fc)==list(timing)==list(val) and len(val)==6
assert len(fc)==len(y)==1228 and np.load(job/'totals.npz')['windows']==610
archived = pd.read_csv(panel/'fc.tsv',sep='\t').StageA


def row(*fields):
    print('| '+' | '.join(map(str,fields))+' |')


def header(*fields):
    print()
    row(*fields)
    row(*['---']*len(fields))


print('# Pilot 18 — End-to-end attention replacement')
print(f"\n{job.name}, {records[0]['gpu']}, {records[-1]['seconds']/3600:.3f} GPU-hours. "
      'Frozen ACESO step 14,500, unchanged fingerprint, BF16 autocast, batch one. '
      'Each pass recomputes the backbone from 524,288 bp. '
      'All nine blocks use the same method. SSA density counts retained raw tokens, '
      'with a mean gist for each omitted chunk.')
print('\nFive warmups plus a hook check per method. CUDA event means across 64 fixed windows '
      'with 64 cells, from GPU input through predictions. Separate instrumented passes measure '
      'the core from post-RoPE to pre-output projection including SSA overhead. '
      'Inclusive attention adds bias construction and pair updates. Both speedup pairs use Original then Fused.')
header('Method','E2E ms','SD','Windows/s','E2E speedups','Core ms','Bias ms','Pair ms',
       'Inclusive ms','Inclusive speedups','Allocated/reserved GiB')
for name,t in timing.items():
    ms = t['ms']
    inc = sum(t['parts'])
    row(name,f'{ms:.2f}',f"{t['sd']:.2f}",f'{1000/ms:.3f}',
        ' / '.join(f"{timing[k]['ms']/ms:.3f}" for k in ('Original','Fused')),
        *[f'{v:.2f}' for v in t['parts']],f'{inc:.2f}',
        ' / '.join(f"{sum(timing[k]['parts'])/inc:.3f}" for k in ('Original','Fused')),
        ' / '.join(f'{v:.3f}' for v in t['memory']))
print('\nStandard validation uses the timing panel. Developmental scores use Pilot 10 '
      'on 610 fold-4 windows, both orientations and 1,228 peaks.')
header('Method','Log r','Per-cell r','Spec r','Loss','Log2FC r','Direction','OLS')
for name,t in val.items():
    x = fc[name].to_numpy()
    m = t['metrics']
    row(name,*[f'{m[k]:.8f}' for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r')],
        f"{m['val_loss']:.10f}",f'{np.corrcoef(x,y)[0,1]:.7f}',
        f'{np.mean(np.sign(x)==np.sign(y)):.2%}',f'{np.polyfit(y,x,1)[0]:.7f}')
print('\nRelative L2 error (%) against Original over all standard windows, '
      'after each complete Transformer block and after Softplus.')
header('Method',*range(1,10),'Prediction')
for name,t in val.items():
    row(name,*[f'{100*v:.4f}' for v in t['rel']])
v = val['Original']
delta = max(abs(a-v['baseline'][k]) for k,a in v['metrics'].items())
print(f'\nOriginal maximum absolute discrepancy across standard metrics {delta:.3g}, '
      f'and across individual Pilot 10 log2FC values {abs(fc.Original-archived).max():.3g}.')
