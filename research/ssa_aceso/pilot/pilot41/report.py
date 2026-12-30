import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
S,T=[pd.read_csv('../pilot31b/'+s+'.tsv',sep='\t') for s in ['states','truth']]
bio=S.group.ne('control').to_numpy()
truth=T.slope.to_numpy()
runs={s:np.load(s+'.npz') for s in 'ABCD'}
v=runs['A']['variant_id']
idx=T.variant_id.map(dict(zip(v,range(128)))).to_numpy()
def effect(y):return np.log2((y[:,1]+1e-4)/(y[:,0]+1e-4))
def rho(a,b):return spearmanr(a.ravel(),b.ravel()).statistic
def sign(a,b):return (np.sign(a)==np.sign(b)).mean()
def fidelity(u,v):
    u,v=u.astype(float).ravel(),v.astype(float).ravel()
    return [np.corrcoef(u,v)[0,1],rho(u,v),np.linalg.norm(v-u)/np.linalg.norm(u),np.linalg.norm(v)/np.linalg.norm(u),sign(u,v)]
def rank(a,b):
    p,q=[np.argsort(-abs(t),axis=1,kind='stable') for t in (a,b)]
    return [*((p[:,:k,None]==q[:,None,:k]).sum((1,2)).mean()/k for k in [1,3,5]),
       np.mean([rho(abs(u),abs(v)) for u,v in zip(a,b)])]
o=runs['A']['y'][0]
x=effect(o).astype(float)
rows=[]; metrics=[];perf=[];slopes=[]
for mode,r in runs.items():
    np.testing.assert_array_equal(v,r['variant_id'])
    secs=r['seconds']
    perf.append(dict(mode=mode,ms=secs.mean()*1000,sd=secs.std()*1000,pairs_sec=1/secs.mean(),speedup=runs['A']['seconds'].mean()/secs.mean(),hours=secs.sum()/3600,allocated=float(r['peak']),reserved=float(r['reserved']),**pd.read_csv(mode+'.tsv',sep='\t').mean().to_dict()))
    for j,y in enumerate(r['y']):
        label=mode+str(j) if mode=='D' else mode
        d=effect(y)
        for name,a,b in [('ref',o[:,0],y[:,0]),('alt',o[:,1],y[:,1]),('delta',x,d)]:
            rows.append([label,name,*fidelity(a,b)])
        for group in ['fetal','adult']:
            for name,mask in [('matched',S.group=='heart'),('blind',S.state=='mean of all cells'),('mismatched',~S.group.isin(['heart','control']))]:
                z=d[:,(S.block==group)&mask].mean(1)[idx]
                slopes.append([label,group,name,rho(z,truth),sign(z,truth)])
        metrics.append((label,d[:,bio].astype(float)))
D=np.stack([effect(y)[:,bio] for y in runs['D']['y']]).astype(float)
err=(D-x[:,bio])**2
sel=err.sum(2).argmin(0)
cell=err.argmin(0)
ref=np.load('../pilot39/predictions.npz')
for i,(name,ids) in enumerate([('D-shared',np.broadcast_to(sel[:,None],cell.shape)),('D-cell',cell)],1):
    pred=D[ids,np.arange(128)[:,None],np.arange(47)[None,:]]
    metrics.append((name,pred))
    print(name,'same P39 choices',np.mean(ids==ref['candidate_id'][2,i]),'relative L2 vs P39',fidelity(ref['delta'][2,i],pred)[2])
answers=[]
for label,d in metrics:
    for group in ['pooled','fetal','adult']:
        mask=np.ones(47,bool) if group=='pooled' else S.block.to_numpy()[bio]==group
        a=x[:,bio][:,mask];b=d[:,mask]
        z=b-a
        answers.append([label,group,(z*z).mean()*1e6,z.var(1).mean()*1e6,*fidelity(a,b),*rank(a,b)])
def write(df,file):
    df.to_csv(file+'.tsv',sep='\t',index=False)
    print(df.to_string(index=False,float_format=lambda q:f'{q:.7g}'))
labels='r rho relL2 rms sign'
write(pd.DataFrame(perf),'timing')
write(pd.DataFrame(rows,columns=('config output '+labels).split()),'fidelity')
write(pd.DataFrame(answers,columns=('config group mse_u centered_u '+labels+' top1 top3 top5 rank').split()),'downstream')
write(pd.DataFrame(slopes,columns='config group condition rho sign'.split()),'gtex')
