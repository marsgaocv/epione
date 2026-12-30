import numpy as np,pandas as pd
from itertools import combinations
from scipy.stats import rankdata
from pathlib import Path
names=['Original','Fused','C0','C1','C2','C3','Mean','Shared','Oracle']
results=[]
def save(name,metric,vals,num=None,den=None):
    assert vals.shape==(2001,) and np.isfinite(vals).all()
    results.append([cohort,group,name,metric,vals[0],*np.percentile(vals[1:],[2.5,97.5]),num,den])
def rate(name,metric,mask,den=None,variant=False):
    w=weights if variant else W
    if den is None:den=np.ones_like(mask,bool)
    num=w@(mask&den)
    d=w@den
    save(name,metric,num/d,num[0],d[0])
def ranks(w):
    j=np.repeat(np.arange(len(T)),w)
    r=rankdata(np.vstack([P[:,idx[j]],truth[j]]),axis=1)
    r-=r.mean(axis=1,keepdims=True)
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    return r[:-1]@r[-1]
for cohort,n,folder in [('P42',128,'../pilot31b'),('P43',836,'../pilot31e')]:
    S,T=[pd.read_csv(Path(folder)/(s+'.tsv'),sep='\t') for s in ['states','truth']]
    base=np.load(Path(folder)/'matched.npz')
    if n==128:
        A,B,C,D=[np.load('../pilot41/'+s+'.npz') for s in 'ABCD']
        v=A['variant_id']
        y=np.stack([A['y'][0],B['y'][0],*D['y']])
        np.testing.assert_array_equal(C['y'][0],y[2])
        times={s:r['seconds'] for s,r in zip('ABCD',[A,B,C,D])}
    else:
        f=np.load('matched.npz')
        v=f['variant_id'];y=f['y']
        np.testing.assert_array_equal(f['methods'],names[:6])
        times=dict(A=base['seconds_original'],B=np.load('B.npz')['seconds'],C=base['seconds_ssa'],D=np.load('D.npz')['seconds'])
    np.testing.assert_array_equal(base['variant_id'],v)
    np.testing.assert_array_equal(base['states'],(S.block+'|'+S.state).to_numpy())
    np.testing.assert_array_equal(base['original'],y[0])
    np.testing.assert_array_equal(base['ssa'],y[2])
    assert len(set(v))==len(v)==n and set(v)==set(T.variant_id)
    truth=T.slope.to_numpy()
    idx=T.variant_id.map(dict(zip(v,range(n)))).to_numpy()
    draws=np.random.default_rng(0).integers(0,n,(2000,n))
    weights=np.stack([np.ones(n,int)]+[np.bincount(i,minlength=n) for i in draws])
    W=weights[:,idx]
    print(cohort,'variants pairs multi',n,len(T),sum(np.bincount(idx)>1))
    group='combined'
    for method,seconds in times.items():
        save(method,'ms',weights@seconds*1000/n)
        print(cohort,method,'ms GPUh',seconds.mean()*1000,seconds.sum()/3600)
    groups=['fetal','adult']
    zlist=[];cnt=[]
    for group in groups:
        mask=(S.block==group)&(S.group=='heart')
        assert mask.sum()==(5 if group=='fetal' else 7)
        def score(raw):
            d=np.log2((raw[:,1]+1e-4)/(raw[:,0]+1e-4))
            return d[:,mask].mean(1)
        z=np.stack([score(a) for a in y]).astype(float)
        assert np.isfinite(z).all()
        zlist.append(z)
        same=np.sign(z[2:,idx])==np.sign(truth)
        cnt.append(np.stack([np.bincount(idx,weights=m,minlength=n) for m in same]))
    cnt=np.stack(cnt)
    shared=cnt.sum(0).argmax(0)
    choices=cnt.argmax(1)
    group='combined'
    rate('SSA','different',choices[0]!=choices[1],variant=True)
    gain=cnt.max(1).sum(0)-cnt.sum(0).max(0)
    assert np.all((gain==0)|(choices[0]!=choices[1]))
    rate('SSA','conflict',gain>0,variant=True)
    print('choices shared fetal adult',[np.bincount(a,minlength=4) for a in [shared,*choices]])
    combined=[]
    for g,group in enumerate(groups):
        z=zlist[g];cand=z[2:];chosen=choices[g]
        same=np.sign(cand[:,idx])==np.sign(truth)
        P=np.vstack([z,cand.mean(0),cand[shared,np.arange(n)],cand[chosen,np.arange(n)]])
        signs=np.sign(P[:,idx])
        correct=signs==np.sign(truth)
        assert correct[-1].sum()==cnt[g].max(0).sum()
        if n==128:
            prior=np.load('../pilot42/'+group+'.npz')
            np.testing.assert_array_equal(prior['oracle'],chosen)
            np.testing.assert_array_equal(prior['predictions'],P[[0,1,2,3,4,5,6,8]])
        np.savez(cohort+'_'+group+'.npz',variant_id=v,methods=names,predictions=P,oracle=chosen,shared=shared)
        rs=np.stack([ranks(w) for w in W])
        acc=(W@correct.T)/W.sum(1)[:,None]
        combined.append(acc)
        for i,name in enumerate(names):
            save(name,'rho',rs[:,i])
            rate(name,'accuracy',correct[i])
            if i<6:rate(name,'rescued',same.any(0),~correct[i])
        for i,j in [(i,j) for i in [6,7,8] for j in [0,1,2]]+[(8,7),(5,0),(5,1)]:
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
    group='combined'
    acc=np.mean(combined,axis=0)
    for i in (7,8):save(names[i],'accuracy',acc[:,i])
    np.testing.assert_allclose(acc[:,8]-acc[:,7],weights@gain/(2*W.sum(1)),atol=1e-14)
    save('Oracle-Shared','delta_acc',weights@gain/(2*W.sum(1)),gain.sum(),2*len(T))
df=pd.DataFrame(results,columns='cohort group name metric estimate lower upper numerator denominator'.split())
prior=pd.read_csv('../pilot42/results.tsv',sep='\t')
m=df[df.cohort=='P42'].merge(prior,on=['group','name','metric'],validate='one_to_one')
assert len(m)==len(prior)
for k in ['estimate','lower','upper','numerator','denominator']:np.testing.assert_allclose(m[k+'_x'],m[k+'_y'],atol=1e-12,rtol=0)
print('P42 all rows verified',len(m))
df.to_csv('results.tsv',sep='\t',index=False)
a,b=[df[df.cohort==s].drop(columns='cohort') for s in ('P42','P43')]
a.merge(b,on=['group','name','metric'],suffixes=('_42','_43'),validate='one_to_one').to_csv('comparison.tsv',sep='\t',index=False)
