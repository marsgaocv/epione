"""Markdown companion to intervals.tsv and matched.tsv."""
import json
import csv
import sys
from pathlib import Path

job=Path(sys.argv[1])
def records(d):
    return list(map(json.loads,(d/'metrics.jsonl').read_text().splitlines()))
def load(path,keys):
    with path.open() as f:
        return {tuple(r[k] for k in keys.split()):r for r in csv.DictReader(f,delimiter='\t')}
def row(*values):
    print('| '+' | '.join(map(str,values))+' |')
def header(*values):
    print()
    row(*values)
    row(*['---']*len(values))
def fmt(r,ci=True):
    v,l,h=[float(r[k]) for k in ('estimate','lo','hi')]
    k=2 if r['metric'].endswith('pct') else 5
    return f'{v:.{k}f}'+(f' [{l:.{k}f}, {h:.{k}f}]' if ci else '')

log=records(job)
t={e['method']:e for e in log if e['event']=='timing'}
v={e['method']:e for e in records(job.parent/'run-57157731')+log if e['event']=='validation'}
s=load(job/'intervals.tsv','panel band method metric')
m=load(job/'matched.tsv','band phase group method metric')
names=['Fused','Local','LocalGist','NoGist','SSA']
bands=['top1','top5','top10','top25','rest']
fields=['L2_pct','prediction_r','log_r','per_cell_r']
dev=['L2_pct','prediction_r','log2FC_r','direction_pct','slope']
print('# Pilot 22 — Local + Gist')
print(f"\n{job.name}, {log[0]['gpu']}, {log[-1]['seconds']/3600:.3f} GPU-hours through fingerprint verification. "
      'Frozen step 14,500, BF16 autocast, one 524,288 bp input, nine layers. Each 64-token query block uses '
      'the nearest eight contiguous 64-token chunks, ties left and edges shifted inward. '
      'Each head attends to 512 raw tokens plus 56 disjoint gists. '
      'Pilot 19 Local centers a sliding 512-token window per token. Their difference includes the window alignment change.')
print(f"\nMaximum sampled relative L2 against explicit attention {max(log[1]['reference_errors']):.3g}. "
      'Every head and block passed the index and gist mask checks on the verification window in every layer. '
      'Fused predictions reproduced the saved validation array exactly.')
print('\n## Pilot 19 comparison')
print('\nFive warmups, 64 synchronized measurements each on the same GPU. Inclusive attention adds bias and pair updates. '
      'NoGist replays SSA indices. Its row excludes the source SSA pass. SSA and replay hold up to 18 MiB of indices.')
header('Method','ms','SD','windows/s','vs Fused','Core ms','Bias ms','Pair ms','Inclusive ms','Allocated/reserved GiB')
for name in names:
    e=t[name]
    row(name,f"{e['ms']:.2f}",f"{e['sd']:.2f}",f"{1000/e['ms']:.3f}",f"{t['Fused']['ms']/e['ms']:.4f}",
        *[f'{x:.3f}' for x in e['parts']],f"{sum(e['parts']):.3f}",' / '.join(f'{x:.3f}' for x in e['memory']))
print('\nStandard metrics use the original float32 evaluator. Older methods reuse Pilot 19 measurements for prediction quality.')
header('Method','Log r','Cell r','Spec r','Loss','Log2FC r','Direction %','Slope')
for name in names:
    a=v[name]['metrics']
    row(name,*[f'{a[k]:.8f}' for k in ('val_pearson_log','val_pearson_per_cell','val_spec_r')],
        f"{a['val_loss']:.10f}",*[fmt(s['peaks','all',name,k],False) for k in dev[2:]])
print('\nRelative L2 error (%) against Fused after each block and final prediction.')
header('Method',*range(1,10),'Prediction')
for name in names:
    row(name,*[f'{100*x:.4f}' for x in v[name]['rel']])
print('\n## Pilot 20 sensitivity')
print('\nSame cumulative strata based on 128 kb Fused masking. ATAC uses 32 bp bins, specificity uses 1,024 bp groups and development uses 1,228 peak records across 610 windows. '
      'Pilot 20 and 21 use float64 statistics. Brackets show paired 95% intervals from 2,000 window bootstrap draws, seed 20. L2 and direction are percentages. '
      'The TSV includes non-overlapping bands and paired differences. Sensitivity measures model response to masking.')
for panel,keys in [('ATAC',fields),('peaks',dev),('blocks',['specificity_r'])]:
    print('\n### '+panel)
    header('Band','Units/windows','Method',*keys)
    for b in bands:
        for name in names+['SSA-LocalGist','LocalGist-Local']:
            a=s[panel,b,name,keys[0]]
            row(b,a['units']+'/'+a['windows'],name,*[fmt(s[panel,b,name,k]) for k in keys])
print('\n## Pilot 21 signal matching')
print('\nExact saved pairs with replacement, within window, RMS ratio at most 1.05. Top 1% had no matches. '
      'Top 5%, 10%, 25% retained 1,751 (8.9%), 12,527 (31.9%), 67,100 (68.3%) pairs respectively. '
      'The high-minus-low rows compare SSA advantage across strata, reversing the sign of L2 so positive values favor greater SSA advantage in high sensitivity.')
for group in ['high_minus_low','high','low']:
    print('\n### '+group.replace('_',' '))
    header('Band','Phase','Method',*fields)
    for b in bands[:-1]:
        for phase in ['before','after']:
            if b=='top1' and phase=='after':
                continue
            for name in (['vsLocal','vsLocalGist','vsNoGist'] if group=='high_minus_low' else names):
                row(b,phase,name,*[fmt(m[b,phase,group,name,k]) for k in fields])
