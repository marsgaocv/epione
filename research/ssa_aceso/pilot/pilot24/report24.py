"""Pilot 24. Paired window bootstrap, following the float64 Pilot 20 estimator."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

job=Path(sys.argv[1])
log=list(map(json.loads,(job/'metrics.jsonl').read_text().splitlines()))
assert log[-1]['event']=='verified' and log[-1]['unchanged']
ck=log[0]
baseline=next(e for e in log if e['event']=='reference')
timing={e['method']:e for e in log if e['event']=='timing'}
val={e['method']:e['metrics'] for e in log if e['event']=='validation'}
names=['Fused','Local_8','LocalGist_8','SSA_8','SSA_4']
label=dict(zip(names,['Fused Dense','Local 12.5%','Local + Gist 12.5%','SSA 12.5%','SSA 6.25%']))
assert list(timing)==list(val)==names
rng=np.random.default_rng(20)
def draws(n):
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),2000)])


def corr(n,x,y,xx,yy,xy):
    return (xy-x*y/n)/np.sqrt(np.maximum(0,xx-x*x/n)*np.maximum(0,yy-y*y/n))


def bin_stats(x,ref,y,mask,W):
    # Sum moments within windows before applying common bootstrap weights.
    rows=[]
    for a,b,c,k in zip(x,ref,y,mask):
        a,b,c=a[k],b[k],c[k]
        raw=[v.sum() for v in (a,b,a*a,b*b,a*b,(a-b)**2)]
        la,lc=np.log1p(a),np.log1p(c)
        rows.append(np.concatenate([[len(a)],raw]+[v.sum(0) for v in (la,lc,la*la,lc*lc,la*lc)]))
    z=W@np.stack(rows)
    n,s,t,ss,tt,st,err=z[:,:7].T
    m=z[:,7:].reshape(len(W),5,64)
    return dict(L2_pct=100*np.sqrt(err/tt),prediction_r=corr(n*64,s,t,ss,tt,st),
                log_r=corr(n*64,*m.sum(2).T),
                per_cell_r=np.nanmean(corr(n[:,None],*m.transpose(1,0,2)),axis=1))


def pooled(x):
    a=np.log1p(x.reshape(64,192,32,64).sum(2))
    return a-a.mean(-1,keepdims=True)



def atac():
    W=draws(64)
    data=np.load(job/'standard.npz')
    y=data['target'].astype(float)
    ref=data['Fused'].astype(float)
    assert y.shape==ref.shape==(64,6144,64)
    b=pooled(y)
    keep=np.abs(b).sum(2)>0
    results={}
    for name in names:
        x=data[name].astype(float)
        m=bin_stats(x,ref,y,np.ones(ref.shape[:2],bool),W)
        a=pooled(x)
        spec=(a*b).sum(2)/(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)+1e-8)
        m['spec']=W@((spec*keep).sum(1)/np.maximum(keep.sum(1),1))/64
        m['loss']=W@data[name+'_loss']/64
        for dtype,expected in [(np.float32,val[name]['val_pearson_log']),(np.float64,m['log_r'][0])]:
            xx,yy=[np.log1p(t.astype(dtype)).ravel() for t in (x,y)]
            np.testing.assert_allclose(pearsonr(xx,yy)[0],expected,rtol=0,atol=1e-7)
            del xx,yy
        for k,old in [('per_cell_r','val_pearson_per_cell'),('spec','val_spec_r'),('loss','val_loss')]:
            np.testing.assert_allclose(m[k][0],val[name][old],atol=1e-9 if k=='loss' else 2e-6)
        results[name]=m
    return results


def developmental(results):
    panel=pd.read_csv(job/'panel.tsv',sep='\t')
    _,wi=np.unique(panel.wi,return_inverse=True)
    assert len(wi)==1228 and wi.max()==609
    assert np.load(job/'totals.npz')['windows']==610
    fc=pd.read_csv(job/'fc.tsv',sep='\t')
    assert list(fc)==names
    w=draws(610)[:,wi]
    n=w.sum(1)
    y=panel.logFC.to_numpy()
    for name in names:
        x=fc[name].to_numpy()
        s,t,ss,tt,st,hit=(w@np.stack([x,y,x*x,y*y,x*y,np.sign(x)==np.sign(y)],1)).T
        results[name].update(fc_r=corr(n,s,t,ss,tt,st),direction=100*hit/n,slope=(st-s*t/n)/(tt-t*t/n))
        np.testing.assert_allclose(results[name]['slope'][0],np.polyfit(y,x,1)[0])
    np.testing.assert_allclose(results['Fused']['fc_r'][0],baseline['fused'])


results=atac()
developmental(results)
pairs=[(s,c) for s in names[3:] for c in names[:3]]
rows=[]
for s,c in [(s,None) for s in names]+pairs:
    for key,v in results[s].items():
        a=v if c is None else v-results[c][key]
        assert len(a)==2001 and np.isfinite(a).all()
        lo,hi=np.percentile(a[1:],[2.5,97.5])
        rows.append([s,c or 'absolute',key,a[0],lo,hi])
ci=pd.DataFrame(rows,columns=['method','reference','metric','estimate','lower','upper'])
ci.to_csv(job/'intervals.tsv',sep='\t',index=False)
ci=ci.set_index(['method','reference','metric'])
def fmt(s,key,c='absolute'):
    v,lo,hi=ci.loc[s,c,key]
    if key=='loss':
        return f'{v:.4g} [{lo:.4g}, {hi:.4g}]'
    k=3 if key in ('L2_pct','direction') else 6
    return f'{v:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]'


def row(*v):
    print('| '+' | '.join(map(str,v))+' |')


def header(*v):
    print()
    row(*v)
    row(*['---']*len(v))


print('# Pilot 24 — Official mouse Axis-Contrast ACESO')
print(f"\n{job.name}, {ck['gpu']}, PyTorch {ck['torch']}. Verified {ck['file']}, step {ck['step']}, "
      f"{ck['tensors']} matching tensors, MD5 {ck['md5']}. The model fingerprint was unchanged after inference.")
print(f"\nDevelopmental baseline r {baseline['fused']:.7f}, prior Pilot 10 r {baseline['archived']:.7f}, "
      f"change {baseline['delta']:+.7f}. The correlation between predicted log2FC vectors was {baseline['agreement']:.7f}.")
print('\n## Pilot 23 evaluation')
print('\nAll nine layers, 524,288 bp, BF16 autocast, one window and 64 validation cells per standard forward. '
      'Relative L2 is computed on final predictions against Axis-Contrast Fused Dense. '
      'Developmental scores cover 1,228 fold-4 peak records in 610 windows using both orientations.')
header('Method','L2 %','Log r','Cell r','Spec r','Loss','Log2FC r','Direction %','OLS')
for s in names:
    v=val[s]
    a=results[s]
    row(label[s],f"{a['L2_pct'][0]:.4f}",*[f'{v[k]:.8f}' for k in ['val_pearson_log','val_pearson_per_cell','val_spec_r']],
        f"{v['val_loss']:.10f}",f"{a['fc_r'][0]:.7f}",f"{a['direction'][0]:.3f}",f"{a['slope'][0]:.7f}")
print('\nFive warmups and 64 synchronized CUDA measurements per method, with separate instrumented passes. '
      'Total attention includes the core, bias and pair updates. End-to-end includes the uncached backbone and readout.')
header('Method','Core ms','Bias ms','Pair ms','Total ms','E2E ms','SD ms','Speedup','Peak allocated/reserved GiB')
for s,t in timing.items():
    row(label[s],*[f'{v:.3f}' for v in t['parts']],f"{sum(t['parts']):.3f}",f"{t['ms']:.3f}",f"{t['sd']:.3f}",
        f"{timing['Fused']['ms']/t['ms']:.4f}",' / '.join(f'{v:.3f}' for v in t['memory']))
print('\n## Window bootstrap')
print('\nPaired 95% percentile intervals, 2,000 replicates, seed 20. All methods use identical draws within each panel. '
      'Resampling keeps all positions and cells together in each of 64 ATAC windows, and all labeled peaks together in each of 610 developmental windows. '
      'Panel depth normalization is fixed. Contrasts are SSA minus comparator. L2 and direction differences use percentage points. '
      'The standard table uses Pilot 23 float32 metrics. This section uses Pilot 20 float64 pooled moments for both point estimates and intervals. '
      'The two Log Pearson reductions were checked directly. Intervals are pointwise.')
for keys in [['L2_pct','prediction_r','log_r','per_cell_r'],['spec','loss','fc_r','direction','slope']]:
    header('Method','Comparator',*keys)
    for s,c in [(s,None) for s in names]+pairs:
        row(label[s],label[c] if c else 'Absolute',*[fmt(s,k,c or 'absolute') for k in keys])
