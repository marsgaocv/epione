"""P31-C, saved P31-B run 57329473 only."""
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
res=[]; cuts=[]; ranks=[]
def corr(x,y):
    x=x-x.mean(axis=-1,keepdims=True);y=y-y.mean(axis=-1,keepdims=True)
    return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
def metrics(x,y):
    return [corr(x,y),corr(rankdata(x),rankdata(y)),np.linalg.norm(y-x)/np.linalg.norm(x)]
def save(section,labels,point,samples):
    low,high=np.percentile(samples,[2.5,97.5],axis=0)
    for k,a,b,c in zip(labels,point,low,high):
        res.append([block,method,section,k,a,b,c])
    print(block,method,section,' '.join(f'{a:.5f}({b:.5f},{c:.5f})' for a,b,c in zip(point,low,high)))
for block in ['fetal','adult']:
    allstates=(s.block==block).to_numpy()
    bio=allstates&(s.group!='control').to_numpy()
    X=O[:,allstates]
    limits=np.quantile(abs(X),[.25,.5,.75])
    Q=np.searchsorted(limits,abs(X),side='left')
    print(block,'quartile boundaries',limits,'biological',bio.sum())
    for method,other in comparisons.items():
        Y=other[:,allstates]
        mismatch=np.sign(X)!=np.sign(Y)
        total=mismatch.sum(1)
        for q in range(4):
            mask=Q==q
            n=mask.sum(); bad=(mismatch&mask).sum()
            cuts.append([block,method,q+1,np.min(abs(X[mask])),np.max(abs(X[mask])),n,bad])
            def stratum(i):
                a=mask[i];x=X[i][a];y=Y[i][a]
                misses=(np.sign(x)!=np.sign(y)).sum()
                return [1-misses/len(x),*metrics(x,y),misses/total[i].sum()]
            save('Q'+str(q+1),['sign','pearson','spearman','relL2','share_of_disagreements'],stratum(slice(None)),[stratum(i) for i in draws])
        x,y=O[:,bio],other[:,bio]
        xc=x-x.mean(1,keepdims=True);yc=y-y.mean(1,keepdims=True)
        def center(i):
            a,b=xc[i].ravel(),yc[i].ravel()
            return [*metrics(a,b),np.linalg.norm(b)/np.linalg.norm(a)]
        save('centered',['pearson','spearman','relL2','rms_ratio'],center(slice(None)),[center(i) for i in draws])
        a,b=[np.argsort(-abs(v),axis=1,kind='stable') for v in (x,y)]
        overlaps=[(a[:,:k,None]==b[:,None,:k]).sum((1,2))/k for k in (1,3,5)]
        rho=corr(rankdata(abs(x),axis=1),rankdata(abs(y),axis=1))
        vals=np.column_stack([*overlaps,rho])
        assert np.isfinite(vals).all()
        names=['top1','top3','top5','rank_rho']
        ranks.append(pd.DataFrame(vals,columns=names).assign(block=block,method=method,variant_id=m['variant_id']))
        save('ranking',names,vals.mean(0),vals[draws].mean(1))
        print('ties',[(np.diff(np.sort(abs(v),axis=1),axis=1)==0).sum() for v in (x,y)])
df=pd.DataFrame(res,columns=['block','method','section','metric','estimate','lo','hi'])
assert np.isfinite(df[['estimate','lo','hi']]).all().all()
df.to_csv('results.tsv',sep='\t',index=False)
pd.DataFrame(cuts,columns=['block','method','q','min_abs','max_abs','n','disagree']).to_csv('quartiles.tsv',sep='\t',index=False)
pd.concat(ranks).to_csv('per_variant.tsv',sep='\t',index=False)
