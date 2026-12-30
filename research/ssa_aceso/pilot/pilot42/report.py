"""P42. Direction oracle per variant, ties in increasing candidate order."""
import numpy as np,pandas as pd
from itertools import combinations
from scipy.stats import rankdata
S,T=[pd.read_csv('../pilot31b/'+s+'.tsv',sep='\t') for s in ['states','truth']]
A,B,C,D=[np.load('../pilot41/'+s+'.npz') for s in 'ABCD']
v=A['variant_id']
assert len(set(v))==len(v)==128 and set(v)==set(T.variant_id)
for data in [A,B,C,D]:
    np.testing.assert_array_equal(data['variant_id'],v)
    np.testing.assert_array_equal(data['states'],(S.block+'|'+S.state).to_numpy())
    np.testing.assert_array_equal(data['alleles'],['REF','ALT'])
np.testing.assert_array_equal(C['y'][0],D['y'][0])
truth=T.slope.to_numpy()
idx=T.variant_id.map(dict(zip(v,range(128)))).to_numpy()
prev=pd.read_csv('../pilot41/gtex.tsv',sep='\t')
draws=np.random.default_rng(0).integers(0,128,(2000,128))
weights=np.stack([np.ones(128,int)]+[np.bincount(i,minlength=128) for i in draws])
W=weights[:,idx]
names=['Original','Fused','C0','C1','C2','C3','Mean','Oracle']
results=[]
def save(name,metric,vals,num=None,den=None):
    assert vals.shape==(2001,) and np.isfinite(vals).all()
    results.append([group,name,metric,vals[0],*np.percentile(vals[1:],[2.5,97.5]),num,den])
def rate(name,metric,mask,den=None,variant=False):
    w=weights if variant else W
    if den is None:den=np.ones_like(mask,bool)
    num=w@(mask&den)
    d=w@den
    save(name,metric,num/d,num[0],d[0])
print('variants pairs multi',len(v),len(T),sum(np.bincount(idx)>1))
for group in ('fetal','adult'):
    mask=(S.block==group)&(S.group=='heart')
    def score(y):
        d=np.log2((y[:,1]+1e-4)/(y[:,0]+1e-4))
        return d[:,mask].mean(1)
    z=np.stack([score(y) for y in [A['y'][0],B['y'][0],*D['y']]]).astype(float)
    assert np.isfinite(z).all()
    cand=z[2:]
    same=np.sign(cand[:,idx])==np.sign(truth)
    cnt=np.stack([np.bincount(idx,weights=m,minlength=128) for m in same])
    chosen=cnt.argmax(0)
    P=np.vstack([z,cand.mean(0),cand[chosen,np.arange(128)]])
    signs=np.sign(P[:,idx])
    correct=signs==np.sign(truth)
    assert correct[-1].sum()==cnt.max(0).sum()
    print(group,'states',mask.sum(),'choices',np.bincount(chosen,minlength=4),'oracle net',int(correct[-1].sum()-same[0].sum()))
    np.savez(group+'.npz',variant_id=v,methods=names,predictions=P,oracle=chosen)
    def ranks(w):
        j=np.repeat(np.arange(len(T)),w)
        r=rankdata(np.vstack([P[:,idx[j]],truth[j]]),axis=1)
        r-=r.mean(axis=1,keepdims=True)
        r/=np.linalg.norm(r,axis=1,keepdims=True)
        return r[:-1]@r[-1]
    rs=np.stack([ranks(w) for w in W])
    acc=(W@correct.T)/W.sum(1)[:,None]
    for i,name in enumerate(names):
        if i<6:
            row=prev[(prev.config==['A','B','D0','D1','D2','D3'][i])&(prev.group==group)&(prev.condition=='matched')].iloc[0]
            np.testing.assert_allclose([rs[0,i],acc[0,i]],[row.rho,row.sign],atol=1e-12,rtol=0)
        save(name,'rho',rs[:,i])
        rate(name,'accuracy',correct[i])
        if i<6:rate(name,'rescued',same.any(0),~correct[i])
    for i in [6,7]:
        for j in [0,1,2]:
            name=names[i]+'-'+names[j]
            save(name,'delta_rho',rs[:,i]-rs[:,j])
            save(name,'delta_acc',acc[:,i]-acc[:,j])
    rate('SSA','split_variants',np.any(np.sign(cand)!=np.sign(cand[0]),axis=0),variant=True)
    rate('SSA','split_pairs',np.any(signs[2:6]!=signs[2],axis=0))
    rate('SSA','all_wrong',~same.any(0))
    rate('SSA','all_correct',same.all(0))
    rate('SSA','common_error_share',~same.any(0),~same.all(0))
    for i,j in combinations(range(6),2):
        name=names[i]+'-'+names[j]
        rate(name,'disagree',signs[i]!=signs[j])
        rate(name,'error_jaccard',~correct[i]&~correct[j],~correct[i]|~correct[j])
        rate(name,'fix_first',correct[j],~correct[i])
df=pd.DataFrame(results,columns='group name metric estimate lower upper numerator denominator'.split())
df.to_csv('results.tsv',sep='\t',index=False)
print('P41 matched results verified')
print(df[(~df.metric.isin(['disagree','error_jaccard','fix_first'])) | (df.name.str.startswith('C') & df.metric.isin(['disagree','error_jaccard']))].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
