"""Reduce CUDA intervals to batch means. Does not import the model."""
from pathlib import Path
from statistics import mean,stdev,median
import csv,json,sys,collections
root=Path(__file__).resolve().parent
job=root.parents[1]/'research/ssa_aceso/pilot'/('run-'+sys.argv[1])
events=[json.loads(x) for x in (job/'metrics.jsonl').read_text().splitlines()]
def select(arm,kind):
    return [x for x in events if x['event']=='batch' and x.get('arm')==arm and x.get('kind')==kind]
def phase(x,s):
    return sum(v for k,v in x['parts'].items() if k.startswith(s+'_'))
def avg(a,k):
    return mean(x['parts'].get(k,0) for x in a)
def save(name,head,rows):
    with open(root/(name+'.csv'),'w') as f:
        w=csv.writer(f)
        w.writerow(head.split())
        w.writerows(rows)
keys=sorted({k for x in events if 'parts' in x for k in x['parts']})
save('raw','arm pass batch wall_ms peak_GiB loss grad '+' '.join(keys),[[x['arm'],x['kind'],x['batch'],x['wall'],x['peak'],x['loss'],x['grad']]+[x['parts'].get(k,0) for k in keys] for x in events if 'parts' in x])
out={}
totals=[]
for arm in 'ABC':
    clean=select(arm,'clean')
    detail=select(arm,'detail')
    fine=select(arm,'fine')
    assert len(clean)==len(detail)==6 and len(fine)==2
    wall=mean(v['wall'] for v in clean)
    d=collections.defaultdict(float)
    for s in ['f','b']:
        # Preserve uninstrumented phase totals and measured cache/data times.
        target=mean(phase(x,s) for x in clean)
        measured=sum(median(x["parts"].get(k,0) for x in detail) for k in keys if k.startswith(s+"_"))
        for k in ['f_cache','f_data'] if s=='f' else []:
            d[k]=avg(clean,k)
            target-=d[k]
            measured-=median(x["parts"][k] for x in detail)
        for k in keys:
            if k.startswith(s+'_') and k not in d:d[k]=median(x["parts"].get(k,0) for x in detail)*target/measured
    d['other']=wall-sum(d.values())
    d['total']=wall
    out[arm]=d
    totals.append([arm,wall,stdev(v['wall'] for v in clean),*[mean(phase(x,s) for x in clean) for s in ['f','b']],max(v['peak'] for v in clean),mean(v['wall'] for v in detail),mean(v['wall'] for v in fine)])
save('summary','arm wall_ms sd_ms forward_incl_IO_ms backward_ms peak_GiB detail_ms fine_ms',totals)
rows=[]
for k in sorted(out['A']):
    a,b,c=[out[x][k] for x in 'ABC']
    if max(a,b,c)==0:continue
    rows.append([k,a,b,c,*[100*out[x][k]/out[x]['total'] for x in 'ABC'],b-c,100*(b-c)/(out['B']['total']-out['C']['total'])])
save('components','component A_ms B_ms C_ms A_pct B_pct C_pct saved_ms share_pct',rows)
for row in totals+rows:print(row[0],*[round(v,3) for v in row[1:]])
finekeys=sorted(k for k in keys if k.startswith('b_') and k[2:] in ('replay_mm','rebuild','expand','softmax','gist_pool','gather','core','reroute') or k.startswith('b_grad_'))
fine_rows=[]
for k in finekeys:
    a,b,c=[avg(select(x,'fine'),k) for x in 'ABC']
    fine_rows.append([k,a,b,c,b-c])
    print(k,*[round(v,3) for v in (a,b,c,b-c)])
save('inner','operation A_ms B_ms C_ms saved_ms',fine_rows)
for x in 'ABC':
    assert any(v.get('arm')==x and v['event']=='verified' for v in events)
    chk=[v for v in events if v['event']=='agreement' and v['arm']==x]
    assert len(chk)==8
    print(x,'full gradient max',max(v['rel'] for v in chk),'tensor max',max(max(v['per_tensor']) for v in chk))
    print(x,'norm tolerance misses',sum(abs(g)>.002*n+1e-10 for v in chk for g,n in zip(v['norm_gap'],v['norm_ref'])))
    print(x,'reference',next(v['error'] for v in events if v['event']=='reference' and v['arm']==x))
    for kind in ('detail','fine'):
        assert all(v['counts']=={'f_calls':72,'b_calls':72} for v in select(x,kind))
with open(root/'checks.json','w') as f:
    json.dump([v for v in events if v['event']!='batch'],f,indent=2)
