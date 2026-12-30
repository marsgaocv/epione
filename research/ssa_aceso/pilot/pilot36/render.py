import csv
from pathlib import Path
rows=list(csv.DictReader(open('comparison.tsv'),delimiter='\t'))
html=['''<!doctype html><html lang="en"><meta charset="utf-8"><title>P36 · Shared bias correction</title>
<style>body{font:15px/1.5 system-ui;max-width:1080px;margin:3em auto;color:#16324b;padding:0 20px}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:6px 10px;white-space:nowrap;border-bottom:1px solid #ddd}th{background:#16324b;color:white}td:nth-child(4){color:#006359;background:#eef9f7}summary{font-size:18px;font-weight:bold;cursor:pointer;margin:12px 0}details{overflow:auto}tr{break-inside:avoid}</style>
<h1>P36 · Shared bias correction</h1>
<p>128 variants. Fixed P35 assignments and pair orientation. All biases use the same within-group donors for each pair, excluding both target states. Intervals use 2,000 paired variant resamples.</p>
<p>MSE is in units of 10⁻⁵. Sign agreement, relative L2 and MSE reduction use percentages, with differences in percentage points. Matched minus comparator is shown for all metrics except MSE reduction, which is 100 × (1 − matched MSE / comparator MSE).</p>''']
for r in csv.DictReader(open('counts.tsv'),delimiter='\t'):
    for subset in ['all','different']:
        n=int(r['total' if subset=='all' else subset])
        html.append('<details open><summary>'+r['group'].title()+' · '+('All pairs' if subset=='all' else 'Different candidate IDs')+f' · {n:,} observations</summary><table><tr><th>Method or contrast</th><th>Metric</th><th>Before</th><th>After</th><th>After − before</th></tr>')
        for method in ['Shared','Matched','Swapped','Matched-Shared','Matched-Swapped']:
            for row in rows:
                if [row[k] for k in ['group','subset','method']]!=[r['group'],subset,method]:continue
                metric=row['metric']
                scale=1e5 if metric=='MSE' else 100 if metric in ('sign','relL2','MSE_reduction') else 1
                html.append('<tr><td>'+method+'</td><td>'+metric.replace('_',' ')+'</td>')
                for key in ('estimate','after','change'):
                    pre='' if key=='estimate' else key+'_'
                    v,l,h=[scale*float(row[k]) for k in (key,pre+'lo',pre+'hi')]
                    html.append(f'<td>{v:.5g} [{l:.5g}, {h:.5g}]</td>')
                html.append('</tr>')
        html.append('</table></details>')
Path('report.html').write_text(''.join(html)+'</html>',encoding='utf8')
