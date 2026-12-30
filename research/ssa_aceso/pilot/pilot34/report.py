import csv
from pathlib import Path
def rows(f):
    with open(f+'.tsv') as h:return list(csv.DictReader(h,delimiter='\t'))
d={(r['protocol'],r['block'],r['method'],r['metric']):r for r in rows('metrics')}
out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pilot 34 · Routing controls</title>
<style>body{max-width:1080px;margin:36px auto;padding:0 18px;font:15px/1.5 system-ui;color:#19324a}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:7px;text-align:left;white-space:nowrap;border-bottom:1px solid #dae2e5}th{background:#173449;color:white}td:nth-child(3){background:#e6f6f3;color:#005e57}details{overflow:auto;border-top:1px solid #c8d6dc}summary{padding:10px;font-weight:bold;cursor:pointer}p{max-width:92ch}strong{color:#006159}small{color:#54687a}</style>
<h1>Pilot 34 · Routing within developmental groups</h1>
<p>128 variants, 24 fetal states and 23 adult states. P33 uses donors across groups. P34 restricts donors, nearest neighbors and permutations to the target group. All controls exclude the held-out state. The oracle is a hindsight reference.</p>
<p>Each estimate includes a 95% percentile interval from 2,000 paired variant draws. Random and shuffled controls average 20 seeds. Agreement, overlap, loss ratios and recovery are fractions. MSE and MSE gains use units of 10⁻⁵. Gain is Shared LOO minus the method, so a positive gain means lower error. Contributions to recovery use the total Shared LOO to oracle gap as denominator.</p>''']
methods=['DNA','Shared','Nearest','Random','Shuffled','Oracle']
def item(p,b,m,k):
    if (p,b,m,k) not in d:return '—'
    r=d[p,b,m,k]
    f=1e5 if k in ('mse','mean_mse','centered_mse') or k.startswith('gain_') else 1
    x,l,h=[float(r[k])*f for k in ['estimate','lo','hi']]
    return f'{x:.5g} <small>[{l:.5g}, {h:.5g}]</small>'
for b in ['fetal','adult']:
    out.append('<h2>'+b.capitalize()+'</h2>')
    for title,ks in [('MSE decomposition','mse mean_mse centered_mse'),('Improvement over Shared LOO','gain_total gain_mean gain_centered recovery contribution_to_recovery_mean contribution_to_recovery_centered'),('Routing and sign','agreement sign'),('Centered fidelity','center_r center_rho center_relL2 center_rms'),('Ranking and loss','top1 top3 top5 rank_rho loss relative_loss'),('Paired nearest minus comparator','agreement mse mean_mse centered_mse sign center_r center_rho center_relL2 center_rms top1 top3 top5 rank_rho loss relative_loss recovery')]:
        contrast=title.startswith('Paired')
        out.append(('<details open>' if title.startswith('MSE') else '<details>')+'<summary>'+title+'</summary><table><tr><th>Method</th><th>P33</th><th>P34</th><th>P34 − P33</th></tr>')
        for k in ks.split():
            out.append('<tr><td colspan="4"><strong>'+k.replace('_',' ')+'</strong></td></tr>')
            for m in (['Nearest-'+i for i in ['Shared','Random','Shuffled','DNA']] if contrast else methods):
                out.append('<tr><td>'+m+'</td>'+''.join('<td>'+item(p,b,m,k)+'</td>' for p in ['P33','P34','P34-P33'])+'</tr>')
        out.append('</table></details>')
Path('report.html').write_text(''.join(out)+'</html>',encoding='utf8')
