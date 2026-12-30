import numpy as np,pandas as pd
from scipy.stats import rankdata
f=np.load('frozen.npz')
a,s=f['shared'],f['specific']
p=f['p']
idx=np.arange(64)
models=np.stack([p[:,0],p[:,1],p[:,2],p[idx,2+a],p[idx[:,None],2+s,np.arange(16)]])
names=['Original','Fused','C0','Shared','Cell']
y,z=[np.load('r%d.npz'%j)['y'] for j in (1,2)]
assert np.array_equal(a,((p[:,2:]-y[:,None])**2).mean(2).argmin(1))
assert np.array_equal(s,((p[:,2:]-y[:,None])**2).argmin(1))
bs=np.vstack([idx,np.random.default_rng(0).integers(64,size=(2000,64))])
W=np.array([np.bincount(t,minlength=64) for t in bs])/64
def corr(x,y):
    u=x-x.mean(-1,keepdims=True);v=y-y.mean(-1,keepdims=True)
    return (u*v).sum(-1)/np.sqrt((u*u).sum(-1)*(v*v).sum(-1))
def pooled(x,y):
    u,v=W@x.mean(1),W@y.mean(1)
    return (W@(x*y).mean(1)-u*v)/np.sqrt((W@(x*x).mean(1)-u*u)*(W@(y*y).mean(1)-v*v))
def rho(x,y):
    out=[]
    for j in range(0,len(bs),25):
        def ranks(t):return rankdata(t[bs[j:j+25]].reshape(len(bs[j:j+25]),-1),axis=1)
        out.extend(corr(ranks(x),ranks(y)))
    return np.array(out)
def center(x):return x-x.mean(1,keepdims=True)
i,j=np.triu_indices(8,1)
def pairs(x):return (x.reshape(64,8,2)[:,i]-x.reshape(64,8,2)[:,j]).reshape(64,-1)
def dev(x):return x[:,1::2]-x[:,::2]
def metrics(x,y):
    d={}
    for tag,fn in [('abs',lambda t:t),('ctr',center),('pair',pairs),('dev',dev)]:
        u,v=fn(x),fn(y)
        d[tag+'_r']=pooled(u,v)
        d[tag+'_mse']=W@((u-v)**2).mean(1)
        d[tag+'_l2']=np.sqrt(d[tag+'_mse']/(W@(v*v).mean(1)))
        if tag in ['pair','dev']:
            d[tag+'_sign']=(W@((u*v)>0).sum(1))/(W@(v!=0).sum(1))
            d[tag+'_rho']=rho(u,v)
    d['logr']=pooled(np.log1p(x),np.log1p(y))
    a=x.argmax(1); b=y.max(1)
    d['top1']=W@(y[idx,a]==b)
    d['loss']=W@(b-y[idx,a])
    rs=corr(rankdata(x,axis=1),rankdata(y,axis=1))
    d['rank']=(W@np.nan_to_num(rs))/(W@np.isfinite(rs))
    return pd.DataFrame(d)
rows=[]
def save(tag,name,df):
    for key,val in df.items():
        rows.append([tag,name,key,val.iloc[0],*np.percentile(val.iloc[1:],[2.5,97.5])])
save('reliability','R1',metrics(y,z))
for tag,t in [('R1',y),('R2',z)]:
    ms=[metrics(x,t) for x in models]
    for name,df in zip(names,ms):save(tag,name,df)
    for a1,a2 in [(4,3),(4,2),(3,2),(4,0)]:
        delta=ms[a1]-ms[a2]
        delta['ctr_gain_pct']=-100*delta.ctr_mse/ms[a2].ctr_mse
        save(tag,names[a1]+'-'+names[a2],delta)
for name,x in zip(names,models):
    v=models[1]
    save('Fidelity',name,pd.DataFrame(dict(r=pooled(x,v),l2=np.sqrt((W@((x-v)**2).mean(1))/(W@(v*v).mean(1))))))
out=pd.DataFrame(rows,columns=['sample','method','metric','value','low','high'])
out.to_csv('results.tsv',sep='\t',index=False)
print('assignments',np.bincount(a,minlength=4),np.bincount(s.ravel(),minlength=4),(a[:,None]!=s).sum())
print(out[(out.metric=='ctr_mse')|(out['sample']=='Fidelity')].to_string(index=False))
