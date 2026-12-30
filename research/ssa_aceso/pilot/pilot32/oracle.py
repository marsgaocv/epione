import numpy as np,pandas as pd
from scipy.stats import rankdata
base=np.load('../pilot31b/matched.npz')
c=np.load('candidates.npz')
states=pd.read_csv('../pilot31b/states.tsv',sep='\t')
assert np.array_equal(c['states'],states.block+'|'+states.state)
assert np.array_equal(c['variant_id'],base['variant_id'])
bio=states.group.ne('control').to_numpy()
group=states.block.to_numpy()[bio]
x=base['delta_original'][:,bio].astype(float)
raw=c['y'][:,:,:,bio]
assert raw.shape==(4,128,2,47)
def effect(y):return np.log2((y[:,:,1]+1e-4)/(y[:,:,0]+1e-4)).astype(float)
D=effect(raw)
err=(D-x)**2
shared=err.sum(2).argmin(0)
cell=err.argmin(0)
ids=np.stack([np.zeros_like(cell),np.broadcast_to(shared[:,None],cell.shape),cell])
pred=raw[ids,np.arange(128)[None,:,None],:,np.arange(47)[None,None,:]].transpose(0,1,3,2)
Y=effect(pred)
np.testing.assert_array_equal(Y,D[ids,np.arange(128)[None,:,None],np.arange(47)[None,None,:]])
e=(Y-x)**2
assert (e[2]<=e[1]).all() and (e[1].sum(1)<=e[0].sum(1)+1e-15).all()
methods=['DNA','Shared','Cell']
print('selection counts',np.bincount(shared,minlength=4),np.bincount(cell.flatten(),minlength=4))
print('timed hours',c['seconds'].sum()/3600)
np.savez_compressed('predictions.npz',variant_id=c['variant_id'],states=c['states'][bio],alleles=c['alleles'],methods=methods,original=c['original'][:,:,bio],delta_original=x,candidate_id=ids,raw=pred,delta=Y)
draws=np.random.default_rng(0).integers(0,128,(2000,128))
res=[]
def corr(a,b):
    a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def fidelity(a,b):
    a=a.ravel(); b=b.ravel()
    return [corr(a,b),corr(rankdata(a),rankdata(b)),np.linalg.norm(a-b)/np.linalg.norm(a),np.linalg.norm(b)/np.linalg.norm(a)]
def stats(a,b,pooled):
    ac=a-a.mean(1,keepdims=True);bc=b-b.mean(1,keepdims=True)
    def basic(i):
        u,v=a[i],b[i]
        return [np.mean((u-v)**2),np.mean(np.sign(u)==np.sign(v)),*fidelity(u,v),*fidelity(ac[i],bc[i])]
    values=np.array([basic(slice(None))]+[basic(i) for i in draws])
    if pooled:return values
    p,q=[np.argsort(-abs(z),axis=1,kind='stable') for z in [a,b]]
    overlaps=[(p[:,:k,None]==q[:,None,:k]).sum((1,2))/k for k in [1,3,5]]
    rho=corr(rankdata(abs(a),axis=1),rankdata(abs(b),axis=1))
    peak=abs(a).max(1)
    loss=peak-abs(a)[np.arange(len(a)),q[:,0]]
    r=np.column_stack([*overlaps,rho,loss,loss/peak])
    return np.column_stack([values,np.vstack([r.mean(0),r[draws].mean(1)])])
def save(metric,method,vals):
    assert np.isfinite(vals).all()
    l,h=np.percentile(vals[1:],[2.5,97.5])
    res.append([block,metric,method,vals[0],l,h])
for block in ['pooled','fetal','adult']:
    ix=np.ones(47,bool) if block=='pooled' else group==block
    A=x[:,ix]; B=Y[:,:,ix]
    Z=np.stack([stats(A,b,block=='pooled') for b in B])
    labels='mse sign pearson spearman relL2 rms center_r center_rho center_relL2 center_rms top1 top3 top5 rank_rho loss rel_loss'.split()
    for k in range(Z.shape[2]):
        for j,name in enumerate(methods):save(labels[k],name,Z[j,:,k])
        save(labels[k],'Cell-Shared',Z[2,:,k]-Z[1,:,k])
    for j in [1,2]:save('reduction_vs_DNA',methods[j],1-Z[j,:,0]/Z[0,:,0])
    save('reduction_vs_shared','Cell',1-Z[2,:,0]/Z[1,:,0])
    print('completed',block)
pd.DataFrame(res,columns='block metric method estimate lo hi'.split()).to_csv('oracle.tsv',sep='\t',index=False)
