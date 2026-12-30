"""P31-D, saved P31-B run 57329473 only."""
from pathlib import Path
import os, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
p=Path(os.environ['GROUP_HOME'])/'marsgao/epione_results/p31b-57329473'
print('matched SHA256',hashlib.sha256((p/'matched.npz').read_bytes()).hexdigest())
m=np.load(p/'matched.npz',allow_pickle=False)
s=pd.read_csv(p/'states.tsv',sep='\t')
assert np.array_equal(m['states'],s.block+'|'+s.state)
assert len(set(m['variant_id']))==128 and list(m['alleles'])==['REF','ALT']
def effect(k):
    y=m[k]
    x=np.log2((y[:,1]+1e-4)/(y[:,0]+1e-4))
    if k!='archive':
        saved=m['delta_'+k]
        print(k,'max rounding difference',np.max(abs(saved-x)))
        np.testing.assert_allclose(x,saved,atol=1e-7,rtol=3e-7)
        x=saved
    assert x.shape==(128,51) and np.isfinite(x).all()
    return x.astype(float)
O=effect('original')
comparisons={'SSA':effect('ssa'),'Archive':effect('archive')}
draws=np.random.default_rng(0).integers(0,128,(2000,128))
assert hashlib.sha256((p/'matched.npz').read_bytes()).hexdigest()=='39afb274193e103757959f16aad9c53be19c5cd5708c132072184c599f771b77'
prior=pd.read_csv('../pilot31c/per_variant.tsv',sep='\t')
res=[]; details=[]
weights=np.stack([np.bincount(i,minlength=128) for i in draws])
def record(section,q,metric,n,point,boot,lower=None,upper=None,pairs=None):
    assert np.isfinite(boot).all()
    lo,hi=np.percentile(boot,[2.5,97.5])
    res.append([block,method,section,q,metric,n,pairs,lower,upper,point,lo,hi])
def quart(x):
    edges=np.quantile(x,[0,.25,.5,.75,1])
    labels=np.searchsorted(edges[1:-1],x)
    assert np.all(np.bincount(labels.ravel())==x.size//4)
    for j in range(4):
        yield j+1,labels==j,edges[j],edges[j+1]
for block in ['fetal','adult']:
    bio=((s.block==block)&(s.group!='control')).to_numpy()
    x=O[:,bio]; a=abs(x); order=np.argsort(-a,axis=1)
    idx=np.arange(len(a)); peak=a.max(1); gap=peak-a[idx,order[:,1]]
    assert (gap>0).all() and bio.sum()==(24 if block=='fetal' else 23)
    for method,other in comparisons.items():
        y=other[:,bio]; b=abs(y); ranked=np.argsort(-b,axis=1)
        assert (np.diff(np.sort(b,axis=1),axis=1)>0).all()
        loss=peak-a[idx,ranked[:,0]]
        wrong=loss>0
        scores={f'top{k}':(order[:,:k,None]==ranked[:,None,:k]).sum((1,2))/k for k in (1,3,5)}
        u,v=[rankdata(z,axis=1)-(z.shape[1]+1)/2 for z in (a,b)]
        scores['rank_rho']=(u*v).sum(1)/(u*u).sum(1)
        check=prior[(prior.block==block)&(prior.method==method)].set_index('variant_id').loc[m['variant_id']]
        for key,value in scores.items():np.testing.assert_allclose(value,check[key],atol=1e-12)
        same=np.sign(x)==np.sign(y)
        scores['sign']=same.mean(1)
        details.append(pd.DataFrame(dict(variant_id=m['variant_id'],block=block,method=method,peak=peak,gap=gap,relative_gap=gap/peak,loss=loss,relative_loss=loss/peak,**scores)))
        for section,axis in [('gap',gap),('relative_gap',gap/peak),('peak',peak)]:
            for q,mask,l,h in quart(axis):
                w=weights[:,mask]
                for key,value in scores.items():
                    if section!='peak' and key!='top1':continue
                    record(section,q,key,mask.sum(),value[mask].mean(),w@value[mask]/w.sum(1),l,h,mask.sum()*bio.sum() if key=='sign' else None)
        for section,mask in [('overall',np.ones(128,bool)),('incorrect',wrong)]:
            for unit,z in [('absolute',loss),('relative',loss/peak)]:
                z=np.where(mask,z,np.nan)
                samp=z[draws]
                for stat,f in [('mean',np.nanmean),('median',np.nanmedian),('p90',lambda v,axis:np.nanpercentile(v,90,axis=axis))]:
                    record(section,0,unit+'_'+stat,mask.sum(),f(z,axis=0),f(samp,axis=1))
        for q,mask,l,h in [(0,np.ones_like(a,bool),0,a.max()),*quart(a)]:
            counts=mask.sum(1); hits=(same&mask).sum(1)
            record('pair',q,'sign',(counts>0).sum(),hits.sum()/counts.sum(),(weights@hits)/(weights@counts),l,h,counts.sum())
            print(block,method,'pair',q,'wrong',counts.sum()-hits.sum())
df=pd.DataFrame(res,columns='block method section q metric variants pairs lower upper estimate lo hi'.split())
df.to_csv('summary.tsv',sep='\t',index=False)
pd.concat(details).to_csv('per_variant.tsv',sep='\t',index=False)
for (stage,sec,q),g in df.groupby(['block','section','q'],sort=False):
    print(stage,sec,q,'%.6g'%g.upper.iloc[0])
    for name,k in g.groupby('method',sort=False):
        print(name,k.variants.iloc[0], ' '.join('%.5g[%.5g,%.5g]'%(r.estimate,r.lo,r.hi) for r in k.itertuples()))
