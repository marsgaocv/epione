"""Render the validated P29 reductions in Markdown."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent

def read(name):
    with (root / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))

summary = read('summary')
a,b,c = summary
def delta(k):
    return float(b[k])-float(c[k])

gap = delta('wall_ms')
comp = {x['component']:x for x in read('components')}
attention = ['core','pool','route','reroute','rebuild']
def savings(phase):
    return sum(float(row['saved_ms']) for k,row in comp.items()
               if k.startswith(phase+'_') and k[2:] in attention)
back = savings('b')
front = savings('f')
fine = read('inner')
mm = sum(float(x['saved_ms']) for x in fine if x['operation'] in ['b_replay_mm','b_grad_matmul'])
checks = json.loads((root/'checks.json').read_text())
lines = []
put = lines.append
def table(header, rows):
    put('')
    put('| '+' | '.join(header)+' |')
    put('|---'+'|---:'*(len(header)-1)+'|')
    for row in rows:
        assert len(row)==len(header)
        put('| '+' | '.join(map(str,row))+' |')
    put('')

put('# Pilot 29 — Where the training time went\n')
put(f"""**SSA saved {gap/1000:.3f} s per eight-window batch ({float(b['wall_ms'])/float(c['wall_ms']):.3f}×).** Backward accounted for {delta('backward_ms')/gap:.1%} of the net difference. The estimated attention path saved {back/1000:.3f} s in backward and {front/1000:.3f} s in forward, including routing and pooling. Together that is {(back+front)/gap:.1%} of the gap. Negative contributions elsewhere offset savings.

[P28](../P28/timing.csv) took 23.076 vs 13.708 s per update averaged over 1,000 steps (1.683×). Step-1,000 inference took 1,047.40 vs 1,019.11 ms per window (1.028×). Inference runs the fused forward only. Training also reconstructs scores and differentiates them in unfused PyTorch. SSA shrinks the backward score grid by 12.8×. Both methods still pay for the decoder and cache.

The fine probes attribute {mm/1000:.3f} s of the difference to replay and gradient matrix products ({mm/gap:.1%} of the main timing gap, indicative only). Other savings include operating on fewer entries in softmax, bias expansion and pointwise gradients. **The attention share measures the deployed implementation.** The fraction that would survive equally optimized fused backward kernels is unidentified. See the [kernel audit and limitations](audit.md).

## Matched profile

Job 57315268 on one L40S. Means in seconds over six batches, sample SD for wall time. Forward includes cache and data. Wall includes clipping and synchronization. No updates. Peak is allocated GiB.""")
table(['Configuration','Forward','Backward','Wall','SD','Peak GiB'],
      [[name]+[f'{float(x[k])/1000:.3f}' for k in ['forward_incl_IO_ms','backward_ms','wall_ms','sd_ms']]+[f"{float(x['peak_GiB']):.2f}"] for name,x in zip(['A · 524 kb Dense','B · 1 Mb Dense','C · 1 Mb SSA 6.25%'],summary)])
put('### Where the wall time changed\n')
put('The first three rows use coarse phase means. The last three use estimated attention components and form a separate decomposition of the same total.')
table(['Interval','B − C, ms','Share'], [[label,f'{v:.2f}',f'{v/gap:.2%}'] for label,v in [
    ('Forward including I/O',delta('forward_incl_IO_ms')),
    ('Backward',delta('backward_ms')),
    ('Residual',gap-delta('forward_incl_IO_ms')-delta('backward_ms')),
    ('Attention forward',front),('Attention backward',back),
    ('Everything outside attention core, replay, routing and pooling',gap-front-back)]])
put('## Paired P28 predictions at step 1,000\n')
put('Only the developmental slope interval excludes zero. SSA produces a slightly flatter predicted response relative to observed log2 fold change. These are nine unadjusted comparisons with 2,000 paired window resamples. Direction differences use percentage points. Loss and MSE retain their original signs.')
table(['Panel','Metric','B','C','C − B','95% CI'],[[x['panel'],x['metric']]+[f'{float(x[k]):.6g}' for k in ['B','C','C_minus_B']]+[f"[{float(x['lo95']):.5g}, {float(x['hi95']):.5g}]"] for x in read('paired')])
put('## Component estimates\n')
put('Milliseconds per batch with percentage of arm wall time in parentheses. Share is B minus C divided by the total wall gap. Core excludes separately timed substeps. Backward rebuild is the head replay. Backward pool and route inside checkpoint replay are distinct from rerouting for gradients.')
labels = dict(core='Attention core',rebuild='Head rebuild',reroute='Route recomputation',pool='Pooling',route='Routing',pair='Pair update',bias='Attention bias',mha_other='Other MHA',qkv='QKV',lora='LoRA',ffn='FFN',data='Data',cache='Feature cache',loss='Loss',readout='Readout',decoder='Decoder and residual')
for phase,title in [('f','Forward'),('b','Backward')]:
    put('### '+title)
    rows=[]
    for key,label in labels.items():
        x=comp.get(phase+'_'+key)
        if x:
            rows.append([label]+[f"{float(x[y+'_ms']):.2f} ({float(x[y+'_pct']):.2f}%)" for y in 'ABC']+[f"{float(x['saved_ms']):.2f}",f"{float(x['share_pct']):.2f}%"])
    table(['Component','A','B','C','Saved ms','Share'],rows)
put('Clipping and wall residuals are listed under other in [components.csv](components.csv).')
put('\n### Inside backward attention\n')
put('Two separately instrumented batches in ms. These intervals overlap the preceding breakdown. Gather includes K/V selection and bias gathering. Rebuild here is its remaining unclassified work.')
table(['Operation','A','B','C','Saved ms'], [[x['operation']]+[f'{float(x[k]):.2f}' for k in ['A_ms','B_ms','C_ms','saved_ms']] for x in fine])
put('## Numerical checks\n')
put('Relative L2 errors in percent. First five columns use a full-length one-head reference. Last two show maxima over eight matched instrumented batches against baseline gradients.')
rows=[]
misses = []
for arm in 'ABC':
    events=[x for x in checks if x.get('arm')==arm]
    ref=next(x['error'] for x in events if x['event']=='reference')
    agree=[x for x in events if x['event']=='agreement']
    assert any(x['event']=='verified' and x['hits']==128 for x in events)
    misses.append(sum(abs(d) > .002*n + 1e-10 for x in agree
                      for d,n in zip(x['norm_gap'], x['norm_ref'])))
    rows.append([arm]+[f'{100*v:.5g}%' for v in ref+[max(x['rel'] for x in agree),max(max(x['per_tensor']) for x in agree)]])
table(['Arm','Output','Q','K','V','Bias','All gradients','Single tensor'],rows)
put(f'Job 57313991 stopped when one SSA tensor norm differed by 1.50 × 10⁻¹⁰ (0.63%). Applying the original tolerance to the rerun gives {misses[0]}, {misses[1]} and {misses[2]} misses out of 640 comparisons each in A, B and C. The rerun uses direct full-gradient relative L2 below 3% with identical loss, and retains per-tensor deviations.\n')
put('All arms passed the loss, gradient, cache and fingerprint checks. See [checks.json](checks.json) for individual differences and [raw.csv](raw.csv) for timings. Each arm used 59 disk and five memory cache entries. To regenerate from the existing run, execute paired.py, summarize.py 57315268 and report.py with the project Python environment.')
(root/'README.md').write_text('\n'.join(lines)+'\n')
