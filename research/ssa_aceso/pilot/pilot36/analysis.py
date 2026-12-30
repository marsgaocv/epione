"""P36. Subtract donor mean errors with fixed P35 assignments."""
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
raw=c['y'][:,:,:,bio]
D=np.log2((raw[:,:,1]+1e-4)/(raw[:,:,0]+1e-4)).astype(float)
np.testing.assert_allclose(D[0],p['delta'][0],atol=1.3e-7,rtol=3e-7)
V=np.arange(128)[:,None]; S=np.arange(47)
group=s.block.to_numpy()[bio]
from itertools import combinations
draws=np.vstack([np.arange(128),np.random.default_rng(0).integers(0,128,(2000,128))])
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
prior=np.load('../pilot35/pair_choices.npz')
assert np.array_equal(prior['states'],names) and np.array_equal(prior['variant_id'],c['variant_id'])
saved={'states':names,'variant_id':prior['variant_id']}
rows=[];counts=[]
configs=['Shared','Matched','Swapped']
methods=configs+['Matched_corrected','Swapped_corrected']
def record(label,metric,before,after):
    row=[block,subset,label,metric]
    for arr in (before,after,after-before):
        assert np.isfinite(arr).all()
        row.extend([arr[0],*np.percentile(arr[1:],[2.5,97.5])])
    rows.append(row)
for block in ('fetal','adult'):
    def old(key):return prior[block+'_'+key]
    g=S[group==block]
    pairs=old('pairs')
    np.testing.assert_array_equal(pairs,list(combinations(g,2)))
    A,B=pairs.T
    J=np.arange(len(A))[None,:]
    truth=old('original')
    np.testing.assert_array_equal(truth,x[:,A]-x[:,B])
    shared,ra,rb=[old(k) for k in ('shared','route_a','route_b')]
    bias=np.empty((4,128,len(A)))
    for j,(a,b) in enumerate(pairs):
        pool=g[(g!=a)&(g!=b)]
        assert len(pool)==(22 if block=='fetal' else 21) and not {a,b}.intersection(pool)
        bias[:,:,j]=(D[:,:,pool]-x[:,pool]).mean(2)
    saved[block+'_bias']=bias
    pred={}
    for m,(ia,ib) in zip(configs,[(shared,shared),(ra,rb),(rb,ra)]):
        yA,yB=D[ia,V,A],D[ib,V,B]
        u,v=bias[ia,V,J],bias[ib,V,J]
        pred[m]=old(m)
        np.testing.assert_allclose(yA-yB,pred[m],atol=2e-6,rtol=1e-6)
        # Evaluate (yA-u)-(yB-v) with exact cancellation for identical IDs.
        corrected=pred[m]-(u-v)
        direct=(yA-u)-(yB-v)
        np.testing.assert_allclose(direct,(yA-yB)-(u-v),rtol=0,atol=2e-15)
        if m=='Shared':
            np.testing.assert_array_equal(corrected,pred[m])
            print(block,'direct subtraction roundoff',np.max(abs(direct-(yA-yB))),'shared delta change',abs(corrected-pred[m]).max())
        else:pred[m+'_corrected']=corrected
        saved[block+'_'+m]=corrected
    different=ra!=rb
    for m in ['Matched','Swapped']:
        np.testing.assert_array_equal(pred[m][~different],pred[m+'_corrected'][~different])
    counts.append([block,len(A),different.size,different.sum(),different.any(1).sum(),different.mean()])
    saved[block+'_pairs']=pairs
    saved[block+'_different']=different
    for subset,mask in [('all',np.ones_like(different)),('different',different)]:
        z=np.stack([estimate(i) for i in draws])
        pre=z[:,:3];post=z[:,[0,3,4]]
        for j,m in enumerate(configs):
            for k,metric in enumerate(['MSE','Pearson','Spearman','relL2','sign']):
                record(m,metric,pre[:,j,k],post[:,j,k])
                if j!=1:record('Matched-'+m,metric,pre[:,1,k]-pre[:,j,k],post[:,1,k]-post[:,j,k])
            if j!=1:record('Matched-'+m,'MSE_reduction',1-pre[:,1,0]/pre[:,j,0],1-post[:,1,0]/post[:,j,0])
        print(block,subset,'MSE',pre[0,:,0],post[0,:,0],flush=True)
keys='group subset method metric'.split()
df=pd.DataFrame(rows,columns=keys+'estimate lo hi after after_lo after_hi change change_lo change_hi'.split())
oldstats=pd.read_csv('../pilot35/metrics.tsv',sep='\t').set_index(keys)
rerun=df.set_index(keys).loc[oldstats.index,oldstats.columns]
print('P35 residual',abs(oldstats.to_numpy()-rerun.to_numpy()).max())
np.testing.assert_allclose(oldstats,rerun,atol=1e-7,rtol=1e-6)
df.to_csv('comparison.tsv',sep='\t',index=False)
np.savez_compressed('corrected.npz',**saved)
pd.DataFrame(counts,columns='group pairs total different variants_with_difference frequency'.split()).to_csv('counts.tsv',sep='\t',index=False)
