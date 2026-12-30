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
arms=['DO','DF','SO','SF']
for arm in arms:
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
    totals.append([arm,wall,stdev(v['wall'] for v in clean),*[mean(phase(x,s) for x in clean) for s in ['f','b']],max(v['peak'] for v in clean),mean(v['wall'] for v in detail),mean(v['wall'] for v in fine),wall/3600])
save('summary','arm wall_ms sd_ms forward_incl_IO_ms backward_ms peak_GiB detail_ms fine_ms GPU_h_per_1k',totals)
rows=[]
for k in sorted(out['DO']):
    vals=[out[x][k] for x in arms]
    if max(vals)>0:
        rows.append([k,*vals,*[100*out[x][k]/out[x]['total'] for x in arms]])
save('components','component DO_ms DF_ms SO_ms SF_ms DO_pct DF_pct SO_pct SF_pct',rows)
for row in totals+rows:print(row[0],*[round(v,3) for v in row[1:]])
save('inner','component DO_ms DF_ms SO_ms SF_ms',[[k,*[avg(select(x,'fine'),k) for x in arms]] for k in keys if k.startswith('b_')])
for x in arms:
    assert any(v.get('arm')==x and v['event']=='verified' for v in events)
    chk=[v for v in events if v['event']=='agreement' and v['arm']==x]
    assert len(chk)==8
    batches=[v for v in events if v.get('arm')==x and v['event']=='batch']
    assert len(batches)==16 and all(v['launches']==(72 if x.endswith('F') else 0) for v in batches)
    for kind in ('detail','fine'):
        assert all(v['counts']=={'f_calls':72,'b_calls':72} for v in select(x,kind))
    print(x,'instrumentation rel',max(v['rel'] for v in chk))
for x in ('D','S'):
    assert [v['loss'] for v in select(x+'O','clean')]==[v['loss'] for v in select(x+'F','clean')]
with open(root/'checks.json','w') as fobj:
    json.dump([v for v in events if v['event']!='batch'],fobj,indent=2)
checks=[]
for e in events:
    if e['event'] not in ('lora','numerical'):continue
    label='Dense' if e['keep']==128 else 'SSA'
    for k,(rel,ma) in e['errors'].items():
        checks.append([label,e['against'],k,rel,ma])
    if e['event']=='lora':
        checks.append([label,e['against'],'LoRA',*e['combined']])
        print(label,e['against'],'LoRA',e['combined'],'max tensor rel',max(v[0] for v in e['errors'].values()))
    else:print(label,e['against'],e['errors'])
save('errors','method reference tensor relative_L2 max_abs',checks)
assert len(checks)==4*(5+72+1)
for a,b in [('DO','SO'),('DF','SF'),('DO','DF'),('SO','SF')]:
    print(a,b,out[a]['total']/out[b]['total'],out[a]['total']-out[b]['total'])
