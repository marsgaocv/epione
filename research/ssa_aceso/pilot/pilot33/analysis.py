"""Pilot 33. Predict P32 routing choices by leave-one-state-out transfer."""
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
other=np.array([S[S!=i] for i in S])
def nearest(a):
    sim=a@a.T
    np.fill_diagonal(sim,-np.inf)
    return np.argsort(-sim,axis=1,kind='stable')[:,:3]
def select(indices):
    out=np.empty((128,47),dtype=int)
    for target,donors in enumerate(indices):
        assert target not in donors and len(set(donors))==len(donors)
        # Slice before computing errors to keep the target out of every fit.
        err=D[:,:,donors]-x[:,donors]
        out[:,target]=np.mean(err**2,axis=2).argmin(axis=0)
    return out
near=nearest(z)
pd.DataFrame(dict(state=names,**{'neighbor'+str(i+1):names[near[:,i]] for i in range(3)})).to_csv('neighbors.tsv',sep='\t',index=False)
seeds=range(20)
random=np.stack([np.array([rng.choice(row,3,replace=False) for row in other]) for rng in [np.random.default_rng([i,1]) for i in seeds]])
shuffled=np.stack([nearest(z[np.random.default_rng([i,2]).permutation(47)]) for i in seeds])
ids={'DNA':np.zeros((1,128,47),int),'Shared':select(other)[None],'Nearest':select(near)[None],
     'Random':np.stack([select(a) for a in random]),'Shuffled':np.stack([select(a) for a in shuffled])}
# Load the hindsight target only after all leave-one-out choices have been made.
oracle=p['candidate_id'][2]
ids['Oracle']=oracle[None]
assert np.array_equal(oracle,((D-x)**2).argmin(0))
np.testing.assert_allclose(D[oracle,V,S],p['delta'][2],atol=1.3e-7,rtol=3e-7)
np.savez_compressed('choices.npz',variant_id=p['variant_id'],states=names,neighbors=near,random_donors=random,shuffled_donors=shuffled,**ids)
print('verified donor exclusions and P32 oracle',flush=True)
draws=np.vstack([np.arange(128),np.random.default_rng(0).integers(0,128,(2000,128))])
W=np.stack([np.bincount(i,minlength=128) for i in draws])/128
def corr(a,b):
    a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def rankboot(a,ii):
    return rankdata(a[ii].reshape(len(ii),-1),axis=1)
def centered(a):
    return a-a.mean(axis=1,keepdims=True)
metrics='agreement mse sign center_r center_rho center_relL2 center_rms top1 top3 top5 rank_rho loss relative_loss'.split()
records=[];perseed=[]
def report(method,k,v):
    assert np.isfinite(v).all()
    lo,hi=np.percentile(v[1:],[2.5,97.5])
    records.append([block,method,k,v[0],lo,hi])
for block in ('fetal','adult'):
    mask=s.block.to_numpy()[bio]==block
    a=x[:,mask]
    assert a.shape[1]==(24 if block=='fetal' else 23)
    ac=centered(a); aa=W@(ac**2).mean(1)
    batches=np.array_split(draws,32)
    ar=[rankboot(ac,ii) for ii in batches]
    order=np.argsort(-abs(a),axis=1,kind='stable')
    peaks=abs(a).max(1)
    def evaluate(choice):
        b=D[choice,V,S][:,mask]
        bc=centered(b)
        bb=W@(bc**2).mean(1)
        sp=np.concatenate([corr(ar[j],rankboot(bc,ii)) for j,ii in enumerate(batches)])
        q=np.argsort(-abs(b),axis=1,kind='stable')
        loss=peaks-abs(a)[np.arange(128),q[:,0]]
        overlap=[(order[:,:k,None]==q[:,None,:k]).sum((1,2))/k for k in [1,3,5]]
        rho=corr(rankdata(abs(a),axis=1),rankdata(abs(b),axis=1))
        return np.column_stack([W@(choice[:,mask]==oracle[:,mask]).mean(1),W@((a-b)**2).mean(1),W@(np.sign(a)==np.sign(b)).mean(1),
            (W@(ac*bc).mean(1))/np.sqrt(aa*bb),sp,np.sqrt((W@((ac-bc)**2).mean(1))/aa),np.sqrt(bb/aa),
            W@np.column_stack([*overlap,rho,loss,loss/peaks])])
    R={}
    for method,choices in ids.items():
        z=np.stack([evaluate(choice) for choice in choices])
        for j,u in enumerate(z):perseed.append([block,method,j,*u[0]])
        R[method]=z.mean(axis=0)
        print(block,method,R[method][0,:3])
    gap=R['Shared'][:,1]-R['Oracle'][:,1]
    assert (gap>0).all()
    for method,r in R.items():
        for j,k in enumerate(metrics):report(method,k,r[:,j])
        report(method,'recovery',(R['Shared'][:,1]-r[:,1])/gap)
    for method in ['Shared','Random','Shuffled','DNA']:
        diff=R['Nearest']-R[method]
        for j,k in enumerate(metrics):report('Nearest-'+method,k,diff[:,j])
        report('Nearest-'+method,'recovery',-diff[:,1]/gap)
df=pd.DataFrame(records,columns=['block','method','metric','estimate','lo','hi'])
old=pd.read_csv('../pilot32/oracle.tsv',sep='\t')
for new,prev in [('DNA','DNA'),('Oracle','Cell')]:
    for k,prior in [('mse','mse'),('sign','sign'),('top1','top1'),('rank_rho','rank_rho'),('relative_loss','rel_loss')]:
        np.testing.assert_allclose(df[(df.method==new)&(df.metric==k)].estimate,old[(old.method==prev)&(old.block!='pooled')&(old.metric==prior)].estimate,rtol=1e-5,atol=1e-8)
df.to_csv('metrics.tsv',sep='\t',index=False)
pd.DataFrame(perseed,columns=['block','method','seed']+metrics).to_csv('seeds.tsv',sep='\t',index=False)
print('P32 checks passed')
