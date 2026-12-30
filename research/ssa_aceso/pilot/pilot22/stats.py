"""Fixed-stratum paired cluster bootstrap. First weight row gives the point estimate."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

job=Path(sys.argv[1])
rng=np.random.default_rng(20)
log=list(map(json.loads,(job/'metrics.jsonl').read_text().splitlines()))
assert log[-1]['event']=='verified' and log[-1]['unchanged']
old=job.parent/'run-57167622'
p21=job.parent/'pilot21'
p19=job.parent/'run-57157731'
previous=list(map(json.loads,(p19/'metrics.jsonl').read_text().splitlines()))
valid={e['method']:e['metrics'] for e in previous+log if e['event']=='validation'}
names=methods=['Fused','SSA','NoGist','Local','LocalGist']
saved=np.load(old/'sensitivity.npz')
results=[]
scores={}
ranks={}
np.seterr(invalid='ignore',divide='ignore')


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


def save(panel,band,name,metric,values,n,nwin,low,high):
    assert np.isfinite(values[0]),(panel,band,name,metric)
    good=values[1:][np.isfinite(values[1:])]
    l,h=np.percentile(good,[2.5,97.5])
    results.append([panel,band,name,metric,n,nwin,low,high,values[0],l,h,len(good)])
    scores[panel,band,name,metric]=values


def store(panel,band,name,stats,mask,wi,sensitivity):
    info=(mask.sum(),np.unique(wi[mask]).size,sensitivity[mask].min(),sensitivity[mask].max())
    for metric,vals in stats.items():
        save(panel,band,name,metric,vals,*info)
        if name in ('Local','NoGist','Fused','LocalGist') and (panel,band,'SSA',metric) in scores:
            save(panel,band,'SSA-'+name,metric,scores[panel,band,'SSA',metric]-vals,*info)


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


def pooled(x):
    a=np.log1p(x.reshape(64,192,32,64).sum(2))
    return a-a.mean(-1,keepdims=True)


def standard():
    data=np.load(old/'standard.npz')
    W=draws(64)
    y=data['target'].astype(float)
    ref=data['Fused'].astype(float)
    assert ref.shape==y.shape==(64,6144,64)
    b=pooled(y)
    keep=np.abs(b).sum(2)>0
    sensitivity=np.sqrt(((ref-data['R128'])**2).mean(2))
    block=np.sqrt((sensitivity.reshape(64,192,32)**2).mean(2))
    np.testing.assert_array_equal(sensitivity,saved['atac'])
    np.testing.assert_array_equal(block,saved['block'])
    ranks['atac']=sensitivity
    ranks['block']=block
    masks=strata(sensitivity)
    groups=strata(block)
    for name in ['SSA','Fused',*names[2:]]:
        x=(np.load(job/'LocalGist.npy') if name=='LocalGist' else data[name]).astype(float)
        assert np.isfinite(x).all()
        if name.startswith('R'):
            ranks[name]=np.sqrt(((x-ref)**2).mean(2))
        a=pooled(x)
        spec=(a*b).sum(2)/(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)+1e-8)
        for band,mask in masks.items():
            if band!='all' and name not in methods:
                continue
            stats=bin_stats(x,ref,y,mask,W)
            if band=='all':
                # Same full-window Poisson-multinomial objective as Pilot 19.
                loss=[]
                for p,t in zip(x,y):
                    p,t=p+1e-6,t+1e-6
                    s=p.sum(0)
                    loss.append((-(t*np.log(p/s)).sum(0)+.2*(s-t.sum(0)*np.log(s))).mean()/6144)
                stats['loss']=W@loss/64
            store('ATAC',band,name,stats,mask,np.broadcast_to(np.arange(64)[:,None],mask.shape),sensitivity)
            group=groups[band]
            used=group&keep
            windows=group.any(1)
            means=(spec*used).sum(1)/np.maximum(used.sum(1),1)
            sp=W@means/(W@windows.astype(float))
            store('blocks',band,name,dict(specificity_r=sp),group,
                  np.broadcast_to(np.arange(64)[:,None],group.shape),block)
            if band=='all':
                for key,val in [('val_pearson_log',stats['log_r'][0]),('val_pearson_per_cell',stats['per_cell_r'][0]),
                                ('val_spec_r',sp[0]),('val_loss',stats['loss'][0])]:
                    if key=='val_pearson_log':
                        # Validate both the old float32 and bootstrap float64 reductions.
                        from scipy.stats import pearsonr
                        for dtype,expected in [(np.float32,valid[name][key]),(np.float64,val)]:
                            a1,b1=[np.log1p(z.astype(dtype)).ravel() for z in (x,y)]
                            np.testing.assert_allclose(pearsonr(a1,b1)[0],expected,rtol=0,atol=1e-7)
                            del a1,b1
                    else:
                        np.testing.assert_allclose(val,valid[name][key],atol=2e-6 if key!='val_loss' else 1e-9)


def developmental():
    panel=pd.read_csv(old/'panel.tsv',sep='\t')
    _,wi=np.unique(panel.wi,return_inverse=True)
    assert len(wi)==1228 and wi.max()==609
    W=draws(610)
    fc=pd.read_csv(old/'fc.tsv',sep='\t')[methods[:4]].copy()
    new=pd.read_csv(job/'fc.tsv',sep='\t')
    np.testing.assert_allclose(fc.Fused,new.Fused,rtol=0,atol=1e-12)
    fc['LocalGist']=new.LocalGist
    sens=saved['peak']
    for band,mask in strata(sens).items():
        z=fc.Fused.to_numpy()[mask]
        y=panel.logFC.to_numpy()[mask]
        weights=W[:,wi[mask]]
        n=weights.sum(1)
        for name in ['SSA','Fused',*names[2:]]:
            if band!='all' and name not in methods:
                continue
            x=fc[name].to_numpy()[mask]
            s,t,u,ss,tt,uu,st,su,err,hits=(weights@np.stack(
                [x,y,z,x*x,y*y,z*z,x*y,x*z,(x-z)**2,np.sign(x)==np.sign(y)],1)).T
            m=dict(L2_pct=100*np.sqrt(err/uu),prediction_r=corr(n,s,u,ss,uu,su),
                   log2FC_r=corr(n,s,t,ss,tt,st),direction_pct=100*hits/n,
                   slope=(st-s*t/n)/(tt-t*t/n))
            for key in ('prediction_r','log2FC_r','slope'):
                m[key][(n<2)|(np.abs(m[key])>1.000001 if key!='slope' else False)]=np.nan
            store('peaks',band,name,m,mask,wi,sens)


standard()
developmental()
for (panel,band,name,metric),vals in list(scores.items()):
    if name=='LocalGist':
        base=next(row for row in results if row[:4]==[panel,band,name,metric])
        save(panel,band,'LocalGist-Local',metric,vals-scores[panel,band,'Local',metric],*base[4:8])
for (panel,band,name,metric),vals in list(scores.items()):
    if band=='top1' and name in ('SSA-Local','SSA-NoGist','SSA-LocalGist'):
        save(panel,'top1_minus_rest',name,metric,vals-scores[panel,'rest',name,metric],
             0,0,np.nan,np.nan)

df=pd.DataFrame(results,columns='panel band method metric units windows min_score max_score estimate lo hi finite_draws'.split())
df.to_csv(job/'intervals.tsv',sep='\t',index=False)
print('Complete',len(df),'rows. Minimum finite bootstrap draws',df.finite_draws.min())

def verify(df,path,index,cols):
    past=pd.read_csv(path,sep='\t').set_index(index)
    actual=df.set_index(index)
    shared=actual.index.intersection(past.index)
    assert len(shared)>100
    np.testing.assert_allclose(actual.loc[shared,cols].to_numpy(float),
                               past.loc[shared,cols].to_numpy(float),atol=1e-10,rtol=0)
    print('Verified',len(shared),'rows from',path)

verify(df,old/'intervals.tsv',['panel','band','method','metric'],['estimate','lo','hi','finite_draws'])

# Pilot 21 fixed-pair analysis. Reset RNG to the original window draws.
rng=np.random.default_rng(20)
W=draws(64)
rows=[]
data=np.load(old/'standard.npz')
ref=data['Fused'].astype(float)
truth=data['target'].astype(float)
predictions={k:data[k].astype(float) for k in methods[:4]}
predictions['Fused']=ref
predictions['LocalGist']=np.load(job/'LocalGist.npy').astype(float)
prior=df.query("panel=='ATAC'").set_index(['band','method','metric'])
masks=strata(saved['atac'])
pairs=np.load(p21/'pairs.npz')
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
    for name in ['Local','NoGist','LocalGist']:
        for key in stats:
            sign=-1 if key=='L2_pct' else 1
            adv=[]
            for group in ('high','low'):
                a=sign*(values[group,'SSA',key]-values[group,name,key])
                store(band,phase,group,'vs'+name,key,a)
                adv.append(a)
            store(band,phase,'high_minus_low','vs'+name,key,adv[0]-adv[1])



for band in ['top1','top5','top10','top25']:
    analyze(band,'before',masks[band],masks['rest'])
    win,h,l=pairs[band].T
    if not len(win):
        assert band=='top1'
        continue
    assert masks[band][win,h].all() and masks['rest'][win,l].all()
    H=[h[win==w] for w in range(64)]
    L=[l[win==w] for w in range(64)]
    analyze(band,'after',H,L)
result=pd.DataFrame(rows,columns='band phase group method metric estimate lo hi finite'.split())
result.to_csv(job/'matched.tsv',sep='\t',index=False)
verify(result,p21/'intervals.tsv',['band','phase','group','method','metric'],['estimate','lo','hi','finite'])
print('Minimum finite draws',result.finite.min())
