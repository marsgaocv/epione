"""Pilot 35. Paired leave-two-states-out routing test."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
p=np.load('../pilot32/predictions.npz')
c=np.load('../pilot32/candidates.npz')
s=pd.read_csv('../pilot31b/states.tsv',sep='\t')
assert np.array_equal(c['states'],s.block+'|'+s.state)
bio=s.group.ne('control').to_numpy()
names=c['states'][bio]
assert np.array_equal(p['states'],names) and np.array_equal(p['variant_id'],c['variant_id'])
x=p['delta_original'].astype(float)
assert x.shape==(128,47) and (s.n_used==64).all()
z=np.load('../pilot31b/inputs.npz')['z'].reshape(51,64,516)[bio].astype(float).mean(axis=1)
z/=np.linalg.norm(z,axis=1,keepdims=True)
assert np.isfinite(z).all()
raw=c['y'][:,:,:,bio]
D=np.log2((raw[:,:,1]+1e-4)/(raw[:,:,0]+1e-4)).astype(float)
np.testing.assert_allclose(D[0],p['delta'][0],atol=1.3e-7,rtol=3e-7)
V=np.arange(128)[:,None]; S=np.arange(47)
group=s.block.to_numpy()[bio]
from itertools import combinations
prev=np.load('../pilot34/choices.npz')
assert np.array_equal(prev['states'],names) and np.array_equal(prev['variant_id'],p['variant_id'])
sim=z@z.T
sim[group[:,None]!=group[None,:]]=-np.inf
np.fill_diagonal(sim,-np.inf)
order=np.argsort(-sim,axis=1,kind='stable')
assert np.array_equal(order[:,:3],prev['neighbors'])
assert np.isfinite(D).all()
draws=np.vstack([np.arange(128),np.random.default_rng(0).integers(0,128,(2000,128))])
rows=[]; counts=[]; donors=[]; saved={'states':names,'variant_id':p['variant_id']}
def choose(eligible):
    assert len(eligible)==len(set(eligible)) and not {a,b}.intersection(eligible)
    assert np.all(group[eligible]==block)
    return np.mean((D[:,:,eligible]-x[:,eligible])**2,axis=2).argmin(axis=0)
def corr(l,r):
    u=l-l.mean()
    v=r-r.mean()
    return (u@v)/np.sqrt((u@u)*(v@v))
def estimate(i):
    # Rebuild the empirical distribution including repeated variant clusters.
    keep=mask[i]
    y=truth[i][keep]
    yr=rankdata(y)
    scale=np.linalg.norm(y)
    result=[]
    for m in methods:
        h=pred[m][i][keep]
        e=h-y
        result.append([np.mean(e*e),corr(y,h),corr(yr,rankdata(h)),np.linalg.norm(e)/scale,
                       np.mean(np.sign(y)==np.sign(h))])
    return np.asarray(result)
def write(label,metric,vals):
    assert np.isfinite(vals).all()
    l,h=np.percentile(vals[1:],[2.5,97.5])
    rows.append([block,subset,label,metric,vals[0],l,h])
methods=['Shared','Matched','Swapped']
for block in ['fetal','adult']:
    g=S[group==block]
    pairs=np.array(list(combinations(g,2)))
    A,B=pairs.T
    assert len(A)==(276 if block=='fetal' else 253)
    shared,ra,rb=[np.empty((128,len(A)),dtype=int) for _ in range(3)]
    for j,(a,b) in enumerate(pairs):
        pool=g[(g!=a)&(g!=b)]
        na=order[a][np.isin(order[a],pool)][:3]
        nb=order[b][np.isin(order[b],pool)][:3]
        assert len(pool)==len(g)-2 and len(na)==len(nb)==3
        shared[:,j],ra[:,j],rb[:,j]=choose(pool),choose(na),choose(nb)
        donors.append([block,names[a],names[b],*names[na],*names[nb]])
    truth=x[:,A]-x[:,B]
    pred={m:D[ca,V,A]-D[cb,V,B] for m,(ca,cb) in zip(methods,[(shared,shared),(ra,rb),(rb,ra)])}
    different=ra!=rb
    assert np.array_equal(pred['Matched'][~different],pred['Swapped'][~different])
    for m,v in dict(pairs=pairs,shared=shared,route_a=ra,route_b=rb,original=truth,**pred).items():
        saved[block+'_'+m]=v
    freqs=different.mean(1)[draws].mean(1)
    counts.append([block,len(A),different.size,different.sum(),different.any(1).sum(),freqs[0],*np.percentile(freqs[1:],[2.5,97.5])])
    print('counts',counts[-1],flush=True)
    for subset,mask in [('all',np.ones_like(different)),('different',different)]:
        rawstats=np.stack([estimate(i) for i in draws])
        for j,m in enumerate(methods):
            for k,metric in enumerate(['MSE','Pearson','Spearman','relL2','sign']):
                write(m,metric,rawstats[:,j,k])
                if j!=1:write('Matched-'+m,metric,rawstats[:,1,k]-rawstats[:,j,k])
            if j!=1:write('Matched-'+m,'MSE_reduction',1-rawstats[:,1,0]/rawstats[:,j,0])
        print(block,subset,'MSE',rawstats[0,:,0],flush=True)
np.savez_compressed('pair_choices.npz',**saved)
pd.DataFrame(rows,columns='group subset method metric estimate lo hi'.split()).to_csv('metrics.tsv',sep='\t',index=False)
pd.DataFrame(counts,columns='group pairs total different variants_with_difference frequency lo hi'.split()).to_csv('counts.tsv',sep='\t',index=False)
pd.DataFrame(donors,columns='group state_A state_B donor_A1 donor_A2 donor_A3 donor_B1 donor_B2 donor_B3'.split()).to_csv('donors.tsv',sep='\t',index=False)
