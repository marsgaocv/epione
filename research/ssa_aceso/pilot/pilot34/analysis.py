"""Pilot 34. Predict P32 routing choices by leave-one-state-out transfer."""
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
other=[S[(S!=i)&(group==group[i])] for i in S]
assert set(map(len,other))=={22,23}
def permute(seed):
    rng=np.random.default_rng([seed,2])
    perm=S.copy()
    for label in ['fetal','adult']:
        g=S[group==label]
        perm[g]=rng.permutation(g)
    assert np.array_equal(group[perm],group)
    return perm
perms=np.stack([permute(i) for i in range(20)])
def nearest(a):
    sim=a@a.T
    sim[group[:,None]!=group[None,:]]=-np.inf
    np.fill_diagonal(sim,-np.inf)
    return np.argsort(-sim,axis=1,kind='stable')[:,:3]
def select(indices):
    out=np.empty((128,47),dtype=int)
    for target,donors in enumerate(indices):
        assert target not in donors and len(set(donors))==len(donors)
        assert (group[donors]==group[target]).all()
        # Slice before computing errors to keep the target out of every fit.
        err=D[:,:,donors]-x[:,donors]
        out[:,target]=np.mean(err**2,axis=2).argmin(axis=0)
    return out
near=nearest(z)
pd.DataFrame(dict(state=names,**{'neighbor'+str(i+1):names[near[:,i]] for i in range(3)})).to_csv('neighbors.tsv',sep='\t',index=False)
seeds=range(20)
random=np.stack([np.array([rng.choice(row,3,replace=False) for row in other]) for rng in [np.random.default_rng([i,1]) for i in seeds]])
shuffled=np.stack([nearest(z[perms[i]]) for i in seeds])
ids={'DNA':np.zeros((1,128,47),int),'Shared':select(other)[None],'Nearest':select(near)[None],
     'Random':np.stack([select(a) for a in random]),'Shuffled':np.stack([select(a) for a in shuffled])}
# Load the hindsight target only after all leave-one-out choices have been made.
oracle=p['candidate_id'][2]
ids['Oracle']=oracle[None]
assert np.array_equal(oracle,((D-x)**2).argmin(0))
np.testing.assert_allclose(D[oracle,V,S],p['delta'][2],atol=1.3e-7,rtol=3e-7)
np.savez_compressed('choices.npz',variant_id=p['variant_id'],states=names,neighbors=near,random_donors=random,shuffled_donors=shuffled,permutations=perms,**ids)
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
metrics='agreement mse sign center_r center_rho center_relL2 center_rms top1 top3 top5 rank_rho loss relative_loss mean_mse centered_mse'.split()
prior=np.load('../pilot33/choices.npz')
assert np.array_equal(prior['states'],names) and np.array_equal(prior['variant_id'],p['variant_id'])
for key in ('DNA','Oracle'):np.testing.assert_array_equal(ids[key],prior[key])
for key in ('neighbors','random_donors','shuffled_donors'):
    assert (prior[key]!=S[:,None]).all()
records=[];perseed=[]; residuals=[];allocation=[]
def report(method,k,v):
    assert np.isfinite(v).all()
    lo,hi=np.percentile(v[1:],[2.5,97.5])
    records.append([protocol,block,method,k,v[0],lo,hi])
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
        meanerr=(a.mean(1)-b.mean(1))**2
        specific=((ac-bc)**2).mean(1)
        total=((a-b)**2).mean(1)
        residuals.append(abs(total-meanerr-specific).max())
        residuals.append(abs(W@total-W@meanerr-W@specific).max())
        np.testing.assert_allclose(total,meanerr+specific,rtol=1e-12,atol=1e-16)
        bb=W@(bc**2).mean(1)
        sp=np.concatenate([corr(ar[j],rankboot(bc,ii)) for j,ii in enumerate(batches)])
        q=np.argsort(-abs(b),axis=1,kind='stable')
        loss=peaks-abs(a)[np.arange(128),q[:,0]]
        overlap=[(order[:,:k,None]==q[:,None,:k]).sum((1,2))/k for k in [1,3,5]]
        rho=corr(rankdata(abs(a),axis=1),rankdata(abs(b),axis=1))
        return np.column_stack([W@(choice[:,mask]==oracle[:,mask]).mean(1),W@((a-b)**2).mean(1),W@(np.sign(a)==np.sign(b)).mean(1),
            (W@(ac*bc).mean(1))/np.sqrt(aa*bb),sp,np.sqrt((W@((ac-bc)**2).mean(1))/aa),np.sqrt(bb/aa),
            W@np.column_stack([*overlap,rho,loss,loss/peaks]),W@meanerr,W@specific])
    both={}
    for protocol,pool in [('P33',prior),('P34',ids)]:
        R={}
        for method in ids:
            vals=np.stack([evaluate(choice) for choice in pool[method]])
            for j,u in enumerate(vals):perseed.append([protocol,block,method,j,*u[0]])
            R[method]=vals.mean(0)
            print(protocol,block,method,R[method][0,[1,-2,-1]],flush=True)
        gap=R['Shared'][:,1]-R['Oracle'][:,1]
        assert (gap>0).all()
        for method,r in R.items():
            gain=R['Shared']-r
            residuals.append(abs(gain[:,1]-gain[:,-2]-gain[:,-1]).max())
            for j,k in enumerate(metrics):report(method,k,r[:,j])
            report(method,'recovery',gain[:,1]/gap)
            for k,j in [('total',1),('mean',-2),('centered',-1)]:
                report(method,'gain_'+k,gain[:,j])
                report(method,'contribution_to_recovery_'+k,gain[:,j]/gap)
            if method!='Shared':
                allocation.append([protocol,block,method,*gain[0,[1,-2,-1]],*(gain[0,-2:]/gain[0,1])])
        for method in ['Shared','Random','Shuffled','DNA']:
            diff=R['Nearest']-R[method]
            for j,k in enumerate(metrics):report('Nearest-'+method,k,diff[:,j])
            report('Nearest-'+method,'recovery',-diff[:,1]/gap)
        both[protocol]=R
    protocol='P34-P33'
    def rec(r,m):return (r['Shared'][:,1]-r[m][:,1])/(r['Shared'][:,1]-r['Oracle'][:,1])
    for m in ids:
        for j,k in enumerate(metrics):report(m,k,both['P34'][m][:,j]-both['P33'][m][:,j])
        report(m,'recovery',rec(both['P34'],m)-rec(both['P33'],m))
print('max identity residual',max(residuals))
assert max(residuals)<1e-14
df=pd.DataFrame(records,columns=['protocol','block','method','metric','estimate','lo','hi'])
keys=['block','method','metric']
old=pd.read_csv('../pilot33/metrics.tsv',sep='\t').set_index(keys)
rebuilt=df[df.protocol=='P33'].set_index(keys).loc[old.index]
print('max P33 reproduction residual',np.max(abs(old.to_numpy()-rebuilt[old.columns].to_numpy())))
np.testing.assert_allclose(rebuilt[old.columns],old,rtol=1e-5,atol=1e-7)
df.to_csv('metrics.tsv',sep='\t',index=False)
df.pivot(index=keys,columns='protocol',values=['estimate','lo','hi']).to_csv('comparison.tsv',sep='\t')
pd.DataFrame(perseed,columns=['protocol','block','method','seed']+metrics).to_csv('seeds.tsv',sep='\t',index=False)
pd.DataFrame(allocation,columns=['protocol','block','method','total_gain','mean_gain','centered_gain','mean_share','centered_share']).to_csv('allocation.tsv',sep='\t',index=False)
