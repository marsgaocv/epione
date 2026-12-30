"""Paired percentile bootstrap. Each sampled variant carries all states and GTEx pairs."""
import numpy as np, pandas as pd
from scipy.stats import rankdata
V,T,S=[pd.read_csv(n+'.tsv',sep='\t') for n in ['variants','truth','states']]
T['i']=T.variant_id.map(dict(zip(V.variant_id,range(128))))
assert T.i.nunique()==128
O,A=[np.load(x+'.npz') for x in ['original','ssa']]
ref=np.load('inputs.npz')['archive']
def delta(y):return np.log2((y[:,1]+1e-4)/(y[:,0]+1e-4))
ys=[q['y'] for q in [O,A]]
ds=[delta(y) for y in ys]
np.savez_compressed('matched.npz',variant_id=V.variant_id.to_numpy(str),states=(S.block+'|'+S.state).to_numpy(str),alleles=['REF','ALT'],archive=ref,original=ys[0],ssa=ys[1],delta_original=ds[0],delta_ssa=ds[1],seconds_original=O['seconds'],seconds_ssa=A['seconds'])
def corr(x,y):
    x=x-x.mean();y=y-y.mean()
    return (x@y)/np.sqrt((x@x)*(y@y))
def rho(x,y):return corr(rankdata(x),rankdata(y))
def agree(x,y):return (np.sign(x)==np.sign(y)).mean()
def fidelity(x,y):
    x=x.astype(float).ravel();y=y.astype(float).ravel()
    return [corr(x,y),rho(x,y),np.linalg.norm(y-x)/np.linalg.norm(x),np.linalg.norm(y)/np.linalg.norm(x),agree(x,y)]
slope=T.slope.to_numpy()
group=T.i.to_numpy()
idx=np.arange(len(T))
bins=np.digitize(abs(T.variant_id.str.split('_').str[1].astype(int)-T.TSS),[500,2000,10000,50000,200000])
print('GTEx pairs',len(T),'bins',np.bincount(bins,minlength=6))
pred={}
for block in ['fetal','adult']:
    same=S.block==block
    for label,mask in [('matched',S.group=='heart'),('blind',S.state=='mean of all cells'),('mismatched',~S.group.isin(['heart','control']))]:
        pred[block+' '+label]=np.array([l[:,same&mask].mean(1)[group] for l in ds])
def summarize(i):
    result={}
    for k,(x,y) in zip(['REF','ALT','delta'],[(ys[0][:,0],ys[1][:,0]),(ys[0][:,1],ys[1][:,1]),ds]):
        result[k]=fidelity(x[i],y[i])
    o,a=O['seconds'][i].mean(),A['seconds'][i].mean()
    result['latency']=[o,a,o/a]
    j=np.repeat(idx,np.bincount(i,minlength=128)[group])
    for name,p in pred.items():
        for label,keep in [('all',idx)]+[(str(k),np.flatnonzero(bins==k)) for k in range(6) if (bins==k).sum()>=30]:
            if label!='all' and ' matched' not in name:continue
            jj=j if label=='all' else j[np.isin(j,keep)]
            x,y=p[:,jj]; z=slope[jj]
            u,v=rho(x,z),rho(y,z)
            g,h=agree(x,z),agree(y,z)
            result[name+' '+label]=[u,v,v-u,g,h,h-g]
    return result
base=summarize(np.arange(128))
rng=np.random.default_rng(0)
boot=[summarize(i) for i in rng.integers(0,128,(2000,128))]
out=[]
for k,v in base.items():
    lo,hi=np.nanpercentile([b[k] for b in boot],[2.5,97.5],axis=0)
    print(k,' '.join(f'{x:.5g}[{l:.5g},{h:.5g}]' for x,l,h in zip(v,lo,hi)))
    names=(['pearson','spearman','relL2','rms_ratio','sign'] if len(v)==5 else ['original_s','ssa_s','speedup'] if len(v)==3 else ['rho_orig','rho_ssa','rho_diff','sign_orig','sign_ssa','sign_diff'])
    out.extend((k,n,x,l,h) for n,x,l,h in zip(names,v,lo,hi))
pd.DataFrame(out,columns=['comparison','metric','estimate','lower','upper']).to_csv('summary.tsv',sep='\t',index=False)
for q in [O,A]: print('GiB, reserved, h',q['peak'],q['reserved'],q['seconds'].sum()/3600)
