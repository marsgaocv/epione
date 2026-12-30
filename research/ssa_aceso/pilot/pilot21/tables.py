from pathlib import Path
import csv
d=Path(__file__).resolve().parent
def read(name):
    with (d/name).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))
def row(*fields):
    print('| '+' | '.join(map(str,fields))+' |')
def header(*fields):
    print()
    row(*fields)
    row(*['---']*len(fields))

print('# Pilot 21 — Signal-matched sensitivity')
print('\nCPU job 57175791 used saved predictions and labels from job 57167622. The unmatched metrics and intervals reproduced Pilot 20. All estimated intervals used 2,000 finite paired draws.')
print('\nSSA reproduced Fused Dense more closely than either comparator in the matched high groups. Its fidelity advantage was larger than in matched controls. The corresponding high-minus-low intervals for both ATAC accuracy metrics include zero. No top 1% position matched, and the top 5% results cover only 8.9% of eligible positions.')
print('\n'+(d/'plan.md').read_text().replace('# Pilot 21 protocol','## Protocol'))
print('RMS values below are multiplied by one million. Control effective size is the squared sum of reuse weights divided by the sum of squared weights. It does not account for window clustering. Each unmatched comparison uses the same 294,912 controls across 64 windows.')
header('Band','Phase','High N','Windows','Control N (unique)','Effective controls','High RMS median [IQR]','Control RMS median [IQR]','Log SMD')
for r in read('balance.tsv'):
    def q(side):
        a,b,c=[float(r[side+'_'+k])*1e6 for k in ('q25','median','q75')]
        return f'{b:.2f} [{a:.2f}, {c:.2f}]'
    after=r['phase']=='after'
    row(r['band'],r['phase'],r['pairs' if after else 'eligible'],r['matched_windows' if after else 'windows'],
        r['unique'] if after else 294912,round(float(r['ess'])) if after else 294912,q('high'),q('low'),f"{float(r['log_smd']):.5f}")
data=read('intervals.tsv')
for group in ('high_minus_low','high','low'):
    print('\n## '+group.replace('_',' '))
    print('\nMethod rows show estimates. Rows starting with vs show the advantage of SSA, positive for lower L2 or higher Pearson. Brackets give paired 95% intervals.')
    header('Band','Phase','Method','L2 (%)','Prediction r','ATAC Log r','ATAC per-cell r')
    vals=[]
    for r in data:
        if r['group']!=group:
            continue
        k=2 if r['metric']=='L2_pct' else 5
        a,b,c=[float(r[m]) for m in ('estimate','lo','hi')]
        vals.append(f'{a:.{k}f} [{b:.{k}f}, {c:.{k}f}]')
        if len(vals)==4:
            row(r['band'],r['phase'],r['method'],*vals)
            vals=[]
