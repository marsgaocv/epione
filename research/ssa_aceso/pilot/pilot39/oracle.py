import numpy as np,pandas as pd
from scipy.stats import rankdata
a=np.load('../pilot32/candidates.npz')
p32=np.load('../pilot32/predictions.npz')
c=np.load('candidates.npz')
for k in ['states','alleles','variant_id','original']:
    np.testing.assert_array_equal(a[k],c[k])
np.testing.assert_array_equal(c['names'],['BC0','B1','B2','B3','C1','C2','C3'])
y=c['y']
np.testing.assert_array_equal(a['y'][0],y[0])
states=pd.read_csv('../pilot31b/states.tsv',sep='\t')
bio=states.group.ne('control').to_numpy()
group=states.block.to_numpy()[bio]
np.testing.assert_array_equal(c['states'][bio],p32['states'])
x=p32['delta_original']
draws=np.random.default_rng(0).integers(0,128,(2000,128))
def corr(a,b):
    a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def stats(u,v):
    z=u-v
    p,q=[np.argsort(-abs(t),axis=1,kind='stable') for t in [u,v]]
    overlap=[(p[:,:k,None]==q[:,None,:k]).sum((1,2))/k for k in [1,3,5]]
    rho=corr(rankdata(abs(u),axis=1),rankdata(abs(v),axis=1))
    peak=abs(u).max(1)
    loss=peak-abs(u)[np.arange(len(u)),q[:,0]]
    vals=np.column_stack([(z**2).mean(1),((z-z.mean(1,keepdims=True))**2).mean(1),
        (np.sign(u)==np.sign(v)).mean(1),*overlap,rho,loss,loss/peak,(u**2).mean(1)])
    r=np.vstack([vals.mean(0),vals[draws].mean(1)])
    r[:,-1]=np.sqrt(r[:,0]/r[:,-1])
    return r
labels='mse centered_mse sign top1 top3 top5 rank_rho loss rel_loss relL2'.split()
results=[]
def save(method,metric,w):
    assert np.isfinite(w).all()
    results.append([cfg,block,method,metric,w[0],*np.percentile(w[1:],[2.5,97.5])])
allids=[]; effects=[]; gains={}
for cfg,raw in zip('ABC',[a['y'],y[:4],y[[0,4,5,6]]]):
    raw=raw[:,:,:,bio]
    D=np.log2((raw[:,:,1]+1e-4)/(raw[:,:,0]+1e-4)).astype(float)
    err=(D-x)**2
    shared=err.sum(2).argmin(0)
    cell=err.argmin(0)
    ids=np.stack([np.zeros_like(cell),np.broadcast_to(shared[:,None],cell.shape),cell])
    Y=D[ids,np.arange(128)[None,:,None],np.arange(47)[None,None,:]]
    if cfg=='A':
        np.testing.assert_array_equal(Y,p32['delta'])
        np.testing.assert_array_equal(ids,p32['candidate_id'])
    allids.append(ids);effects.append(Y)
    for block in ['pooled','fetal','adult']:
        ix=np.ones(47,bool) if block=='pooled' else group==block
        z=np.stack([stats(x[:,ix],v[:,ix]) for v in Y])
        for method,w in zip(['DNA','Shared','Cell','Shared-Cell'],[*z,z[1]-z[2]]):
            for label,t in zip(labels,w.T):save(method,label,t)
        gain=z[1,:,0]-z[2,:,0]
        assert (gain>=0).all()
        if cfg=='A':gains[block]=gain
        else:save('Cell','retained',gain/gains[block])
np.savez_compressed('predictions.npz',configs=list('ABC'),methods=['DNA','Shared','Cell'],variant_id=c['variant_id'],states=p32['states'],delta_original=x,delta=effects,candidate_id=allids)
df=pd.DataFrame(results,columns='config block method metric estimate lo hi'.split())
prev=pd.read_csv('../pilot32/oracle.tsv',sep='\t')
m=df[df.config=='A'].merge(prev,on=['method','metric','block'])
assert len(m)>50
for k in ['estimate','lo','hi']:np.testing.assert_allclose(m[k+'_x'],m[k+'_y'],atol=1e-14)
df.to_csv('oracle.tsv',sep='\t',index=False)
print('P32 verified',len(m),'rows. Timed GPU hours A, BC0, B1-3, C1-3')
print(a['seconds'].sum()/3600,*[t.sum()/3600 for t in np.split(c['seconds'],[1,4])])
print(df[df.metric.isin(['mse','retained'])].to_string(index=False))
