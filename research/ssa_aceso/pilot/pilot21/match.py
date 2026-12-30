"""Pilot 21. No model code. Uses only fixed Pilot 20 arrays."""
from pathlib import Path
import numpy as np
import pandas as pd
import os
out=Path(__file__).resolve().parent
old=out.parent/'run-57167622'
rng=np.random.default_rng(20)
np.seterr(invalid='ignore',divide='ignore')
caliper=np.log(1.05)

# These functions are copied unchanged from pilot20/report20.py.
def draws(n):
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),2000)])


def strata(score):
    n=score.size
    order=np.argsort(-score.ravel(),kind='stable')
    rank=np.empty(n,int)
    rank[order]=np.arange(n)
    rank=rank.reshape(score.shape)
    masks={'all':rank<n}
    last=0
    for p in [1,5,10,25]:
        end=(p*n+99)//100
        masks[f'top{p}']=rank<end
        if last:
            masks[f'{last}-{p}']=(rank>=(last*n+99)//100)&(rank<end)
        last=p
    masks['rest']=rank>=end
    return masks


def corr(n,x,y,xx,yy,xy):
    return (xy-x*y/n)/np.sqrt(np.maximum(0,xx-x*x/n)*np.maximum(0,yy-y*y/n))


def bin_stats(x,ref,y,mask,W):
    # Sum moments within windows before applying common bootstrap weights.
    rows=[]
    for a,b,c,k in zip(x,ref,y,mask):
        a,b,c=a[k],b[k],c[k]
        raw=[v.sum() for v in (a,b,a*a,b*b,a*b,(a-b)**2)]
        la,lc=np.log1p(a),np.log1p(c)
        rows.append(np.concatenate([[len(a)],raw]+[v.sum(0) for v in (la,lc,la*la,lc*lc,la*lc)]))
    z=W@np.stack(rows)
    n,s,t,ss,tt,st,err=z[:,:7].T
    m=z[:,7:].reshape(len(W),5,64)
    return dict(L2_pct=100*np.sqrt(err/tt),prediction_r=corr(n*64,s,t,ss,tt,st),
                log_r=corr(n*64,*m.sum(2).T),
                per_cell_r=np.nanmean(corr(n[:,None],*m.transpose(1,0,2)),axis=1))


def match(x,high,low):
    candidate=np.flatnonzero(low)
    h=np.flatnonzero(high)
    if not len(candidate):
        return h[:0],candidate
    v,first=np.unique(x[candidate],return_index=True)
    k=np.searchsorted(v,x[h])
    left=np.maximum(0,k-1)
    right=np.minimum(len(v)-1,k)
    chosen=np.where(abs(x[h]-v[left])<=abs(x[h]-v[right]),left,right)
    c=candidate[first[chosen]]
    keep=abs(x[h]-x[c])<=caliper
    return h[keep],c[keep]


def summary(h,l,denom):
    d=np.log(h)-np.log(l) if len(h)==len(l) else None
    return dict(high_q25=np.quantile(h,.25),high_median=np.median(h),high_q75=np.quantile(h,.75),
                low_q25=np.quantile(l,.25),low_median=np.median(l),low_q75=np.quantile(l,.75),
                high_mean=h.mean(),low_mean=l.mean(),log_smd=(np.log(h).mean()-np.log(l).mean())/denom,
                median_ratio=np.exp(np.median(abs(d))) if d is not None else None,
                max_ratio=np.exp(abs(d).max()) if d is not None else None)


def store(band,phase,group,name,key,values):
    good=values[1:][np.isfinite(values[1:])]
    ci=np.percentile(good,[2.5,97.5]) if len(good) else [np.nan]*2
    rows.append([band,phase,group,name,key,values[0],*ci,len(good)])


def analyze(band,phase,H,L):
    values={}
    for group,indices in [('high',H),('low',L)]:
        for name,x in predictions.items():
            stats=bin_stats(x,ref,truth,indices,W)
            for key,v in stats.items():
                store(band,phase,group,name,key,v)
                values[group,name,key]=v
                if phase=='before':
                    prev=prior.loc[(band if group=='high' else 'rest',name,key)]
                    np.testing.assert_allclose([v[0],*np.percentile(v[1:],[2.5,97.5])],
                                               prev[['estimate','lo','hi']].to_numpy(float),atol=1e-10,rtol=0)
    for name in ['Local','NoGist']:
        for key in stats:
            sign=-1 if key=='L2_pct' else 1
            adv=[]
            for group in ('high','low'):
                a=sign*(values[group,'SSA',key]-values[group,name,key])
                store(band,phase,group,'vs'+name,key,a)
                adv.append(a)
            store(band,phase,'high_minus_low','vs'+name,key,adv[0]-adv[1])


print('CPU job',os.environ['SLURM_JOB_ID'])
data=np.load(old/'standard.npz')
ref=data['Fused'].astype(float)
assert ref.shape==(64,6144,64)
sensitivity=np.sqrt(((ref-data['R128'])**2).mean(2))
np.testing.assert_array_equal(sensitivity,np.load(old/'sensitivity.npz')['atac'])
signal=np.sqrt((ref**2).mean(2))
assert (signal>0).all()
x=np.log(signal)
masks=strata(sensitivity)
low=masks['rest']
W=draws(64)
rows=[]
balance=[]
pairs={}
cohorts={}
for p in (1,5,10,25):
    b=f'top{p}'
    high=masks[b]
    hc=[match(*a) for a in zip(x,high,low)]
    H,L=zip(*hc)
    win=np.repeat(np.arange(64),list(map(len,H)))
    hi,li=np.concatenate(H),np.concatenate(L)
    pairs[b]=np.column_stack([win,hi,li])
    assert high[win,hi].all() and low[win,li].all()
    assert (abs(x[win,hi]-x[win,li])<=caliper).all()
    counts=np.unique(win*6144+li,return_counts=True)[1]
    denom=np.sqrt((x[high].var(ddof=1)+x[low].var(ddof=1))/2)
    info=dict(band=b,eligible=high.sum(),windows=high.any(1).sum(),pairs=len(win),
              matched_windows=len(set(win)),unique=len(counts),coverage=len(win)/high.sum(),
              ess=len(win)**2/(counts@counts) if len(win) else 0,max_reuse=counts.max(initial=0))
    balance.append(dict(**info,phase='before',**summary(signal[high],signal[low],denom)))
    if len(win):
        balance.append(dict(**info,phase='after',**summary(signal[win,hi],signal[win,li],denom)))
    cohorts[b]=(high,H,L,len(win))
np.savez(out/'pairs.npz',**pairs)
pd.DataFrame(balance).to_csv(out/'balance.tsv',sep='\t',index=False)
truth=data['target'].astype(float)
predictions={k:data[k].astype(float) for k in ['SSA','Local','NoGist']}
prior=pd.read_csv(old/'intervals.tsv',sep='\t').query("panel=='ATAC'").set_index(['band','method','metric'])
for b,(high,H,L,n) in cohorts.items():
    analyze(b,'before',high,low)
    if n:
        analyze(b,'after',H,L)
result=pd.DataFrame(rows,columns='band phase group method metric estimate lo hi finite'.split())
result.to_csv(out/'intervals.tsv',sep='\t',index=False)
print('Verified Pilot 20 strata, estimates and confidence intervals. Minimum finite draws',result.finite.min())
