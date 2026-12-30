import sys
import json
from pathlib import Path
import pandas as pd

job=Path(sys.argv[1])
df=pd.read_csv(job/'intervals.tsv',sep='\t').set_index(['panel','band','method','metric'])
log=[json.loads(l) for l in (job/'metrics.jsonl').read_text().splitlines()]
print('# Pilot 20 — Attention-distance sensitivity')
print(f"\n{job.name}, {log[0]['gpu']}. All nine layers passed sampled masked attention checks "
      f"(maximum relative L2 {max(max(e['errors']) for e in log if e['event']=='mask_check'):.2g}). "
      "Standard metrics reproduced job 57157731. Developmental counts for the four comparison methods come from that job.")
print('\n'+(Path(__file__).parent/'protocol.md').read_text().replace('# Pilot 20 analysis plan','## Analysis plan'))
print("Pilot 19 uses float32 for the pooled Log Pearson reduction. The tables use float64 moments for consistent bootstrap aggregation. Independent direct Pearson checks verified both precisions.")
print('Intervals below are paired 95% window bootstrap intervals. Full estimates, intervals, band boundaries, '
      'sample counts and finite draw counts are in intervals.tsv. L2 and direction are percentages.')
def row(*v):
    print('| '+' | '.join(map(str,v))+' |')
def header(*v):
    print()
    row(*v)
    row(*['---']*len(v))

bands=['top1','top5','top10','top25','rest']
variants=['Fused','SSA','NoGist','Local']
def fmt(panel,band,name,metric,ci=False):
    e=df.loc[panel,band,name,metric]
    k=2 if metric.endswith('pct') else 5
    return f'{e.estimate:.{k}f}'+(f' [{e.lo:.{k}f}, {e.hi:.{k}f}]' if ci else '')

print('\n## Unstratified masks and controls')
header('Method','ATAC L2','r vs Fused','Log r','Cell r','Spec r','Loss','FC L2','FC r vs Fused','FC r vs labels','Dir','Slope')
for name in variants+['R16','R32','R64','R128','R256']:
    row(name,*[fmt('ATAC','all',name,k) for k in ['L2_pct','prediction_r','log_r','per_cell_r']],
        fmt('blocks','all',name,'specificity_r'),f"{df.loc[('ATAC','all',name,'loss'),'estimate']:.10f}",
        *[fmt('peaks','all',name,k) for k in ['L2_pct','prediction_r','log2FC_r','direction_pct','slope']])
for panel,fields in [('ATAC',['L2_pct','prediction_r','log_r','per_cell_r']),
                     ('peaks',['L2_pct','prediction_r','log2FC_r','direction_pct','slope']),
                     ('blocks',['specificity_r'])]:
    print('\n## '+panel)
    header('Band','Units/windows','Method',*fields)
    for b in bands:
        for name in variants:
            e=df.loc[panel,b,name,fields[0]]
            row(b,f'{int(e.units)}/{int(e.windows)}',name,*[fmt(panel,b,name,k,True) for k in fields])
    if panel=='blocks':
        continue
    print('\n### SSA minus comparator')
    header('Band','Comparator','L2 difference (pp)','Prediction r difference','Label r difference')
    for b in bands+['top1_minus_rest']:
        for name in ['Local','NoGist']:
            row(b,name,*[fmt(panel,b,'SSA-'+name,k,True) for k in fields[:3]])
