"""Pilot 26. Paired window bootstrap, following the float64 Pilot 20 estimator."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

job=Path(sys.argv[1])
log=list(map(json.loads,(job/'metrics.jsonl').read_text().splitlines()))
assert log[-1]['event']=='verified' and log[-1]['unchanged']
ck=log[0]
prior=job.parent/'run-57203800'
timing={e['method']:e for e in log if e['event']=='timing'}
val={e['method']:e['metrics'] for e in log if e['event']=='validation'}
names=['F524','S524','O1','F1','G1','S1','S6']
label=dict(zip(names,['524 Fused','524 SSA 12.5%','1M Original','1M Fused','1M Local + Gist 12.5%','1M SSA 12.5%','1M SSA 6.25%']))
paths=[('F1','F524'),('S1','S524'),('S6','S524')]
W=None
assert list(timing)==list(val)==names
rng=np.random.default_rng(20)
def draws(n):
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),2000)])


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



def atac():
    global W
    W=draws(64)
    data=np.load(job/'standard.npz')
    y=data['target'].astype(float)
    ref=data['F524'].astype(float)
    np.testing.assert_array_equal(y,np.load(prior/'standard.npz')['target'])
    assert y.shape==ref.shape==(64,6144,64)
    b=pooled(y)
    keep=np.abs(b).sum(2)>0
    results={}
    for name in names:
        if name=='O1':
            ref=data['F1'].astype(float)
        x=data[name].astype(float)
        m=bin_stats(x,ref,y,np.ones(ref.shape[:2],bool),W)
        a=pooled(x)
        spec=(a*b).sum(2)/(np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)+1e-8)
        m['spec']=W@((spec*keep).sum(1)/np.maximum(keep.sum(1),1))/64
        m['loss']=W@data[name+'_loss']/64
        for dtype,expected in [(np.float32,val[name]['val_pearson_log']),(np.float64,m['log_r'][0])]:
            xx,yy=[np.log1p(t.astype(dtype)).ravel() for t in (x,y)]
            np.testing.assert_allclose(pearsonr(xx,yy)[0],expected,rtol=0,atol=1e-7)
            del xx,yy
        for k,old in [('per_cell_r','val_pearson_per_cell'),('spec','val_spec_r'),('loss','val_loss')]:
            np.testing.assert_allclose(m[k][0],val[name][old],atol=1e-9 if k=='loss' else 2e-6)
        results[name]=m
    return results


def developmental(results):
    panel=pd.read_csv(job/'panel.tsv',sep='\t')
    _,wi=np.unique(panel.wi,return_inverse=True)
    assert len(wi)==1228 and wi.max()==609
    assert np.load(job/'totals.npz')['windows']==610
    fc=pd.read_csv(job/'fc.tsv',sep='\t')
    assert list(fc)==names
    w=draws(610)[:,wi]
    n=w.sum(1)
    y=panel.logFC.to_numpy()
    for name in names:
        x=fc[name].to_numpy()
        s,t,ss,tt,st,hit=(w@np.stack([x,y,x*x,y*y,x*y,np.sign(x)==np.sign(y)],1)).T
        results[name].update(fc_r=corr(n,s,t,ss,tt,st),direction=100*hit/n,slope=(st-s*t/n)/(tt-t*t/n))
        np.testing.assert_allclose(results[name]['slope'][0],np.polyfit(y,x,1)[0])

    assert (job/'panel.tsv').read_bytes()==(prior/'panel.tsv').read_bytes()


results=atac()
developmental(results)
pairs=[('S524','F524')]+[(s,c) for i,s in enumerate(names[2:]) for c in names[2:2+i]]+paths
rows=[]
def add(s,c,key,a):
    assert len(a)==2001 and np.isfinite(a).all()
    rows.append([s,c,key,a[0],*np.percentile(a[1:],[2.5,97.5])])

for s,c in [(s,None) for s in names]+pairs:
    for key,v in results[s].items():
        add(s,c or 'absolute',key,v if c is None else v-results[c][key])

# Use paired differences of raw final rates. Pool moments over bins and cells.
data=np.load(job/'standard.npz')
def delta(s,c):
    return data[s].astype(float)-data[c]
dense=delta(*paths[0])
for s,c in paths:
    x=delta(s,c)
    moments=np.array([[a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum(),((a-b)**2).sum()]
                      for a,b in zip(x,dense)])
    sx,sy,xx,yy,xy,err=(W@moments).T
    n=dense.size
    add(s,c,'delta_r',corr(n,sx,sy,xx,yy,xy))
    add(s,c,'delta_rms',np.sqrt(xx/n))
    add(s,c,'delta_L2_pct',100*np.sqrt(err/yy))

times={}
for s in names:
    t=np.load(job/(s+'.npz'))
    a=np.column_stack((t['parts'][:,0],t['parts'].sum(1),t['ms']))
    assert a.shape==(64,3) and (a>0).all()
    times[s]=W@a/64
    np.testing.assert_allclose(times[s][0,2],timing[s]['ms'])
    for i,key in enumerate(['core','total','e2e']):
        add(s,'absolute',key+'_ms',times[s][:,i])
for s in names:
    for c in (['F524'] if s in names[:2] else ['O1','F1']):
        for i,key in enumerate(['core','total','e2e']):
            add(s,c,key+'_speedup',times[c][:,i]/times[s][:,i])
for s,c in paths:
    for i,key in enumerate(['core','total','e2e']):
        add(s,c,key+'_scaling',times[s][:,i]/times[c][:,i])
ci=pd.DataFrame(rows,columns=['method','reference','metric','estimate','lower','upper'])
ci.to_csv(job/'intervals.tsv',sep='\t',index=False)
ci=ci.set_index(['method','reference','metric']).sort_index()
def fmt(s,c,k):
    v,l,h=ci.loc[(s,c,k)]
    return f'{v:.5g} [{l:.4g}, {h:.4g}]'
def row(*v):
    print('| '+' | '.join(map(str,v))+' |')
def header(*v):
    print()
    row(*v)
    row(*['---']*len(v))
def ratio(a,b):
    return ' / '.join(f'{t:.3f}' for t in times[a][0]/times[b][0])
print('# Pilot 26 — Training-free single-window context extension')
print(f"""
{job.name} used one {ck['gpu']} with PyTorch {ck['torch']} and BF16 autocast.
Official {ck['file']} at step 4,000, MD5 {ck['md5']}. All 156 tensors matched.
The P24 fingerprint matched before inference and stayed unchanged. Fold 4 only.

Each 196,608 bp target has 163,840 or 425,984 bp per flank. The entire shorter input
matched the center of the longer one for every window. Native RoPE supports 8,192 tokens.
The pair grid grows from 256² to 512² with native relative features. Original Dense expands
each bias 16 × 16. Fused and sparse kernels index those tiles directly. The wrapper and
Local + Gist now derive dimensions from sequence length. With 64 tokens per block, 12.5%
keeps 8/64 or 16/128 blocks and 6.25% keeps 8/128. All nine layers run before the native
center crop with 8,192 bp decoder margins. Removing the margins and pooling at 32 bp gives
6,144 bins. Each configuration passed shape and finite-output checks before benchmarking.

## Efficiency

Five warmups and 64 synchronized uncached CUDA forwards each, one window and 64 cells.
A separate pass measures core, bias and pair updates. Their sum gives total attention.
Memory is peak allocated / reserved GiB. Speedup triples are core / total / end-to-end.
No short Original run was included.
""")
header('Method','Core ms','Bias ms','Pair ms','Total ms','E2E ms','SD ms','GiB','vs Original','vs Fused')
for s,t in timing.items():
    row(label[s],*[f'{v:.3f}' for v in t['parts']],f"{sum(t['parts']):.3f}",f"{t['ms']:.3f}",f"{t['sd']:.3f}",
        ' / '.join(f'{v:.3f}' for v in t['memory']),ratio('O1',s) if s in names[2:] else '—',
        ratio('F524' if s in names[:2] else 'F1',s))
print('\n## Accuracy\n\nPrediction r and relative L2 use same-length Fused Dense. ATAC uses the P24 float32 reductions.')
header('Method','L2 %','Pred r','Log r','Cell r','Spec r','Loss','Log2FC r','Direction %','OLS')
for s in names:
    a=results[s]
    row(label[s],f"{a['L2_pct'][0]:.4f}",f"{a['prediction_r'][0]:.7f}",
        *[f'{val[s][k]:.8g}' for k in ['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss']],
        *[f'{a[k][0]:.7g}' for k in ['fc_r','direction','slope']])
print("""
## Context changes

Each row subtracts its short baseline from its long predictions. Pearson and relative L2
compare this change to the Fused change over all final ATAC bins and cells. RMS is in raw
prediction units. The 6.25% row changes both density and length.

All intervals are paired pointwise 95% percentiles from 2,000 draws with seed 20.
P24 float64 moments use the same 64 whole windows for every method and length.
Developmental estimates resample 610 windows containing 1,228 peak records with both
orientations and fixed panel depth normalization. The accompanying intervals.tsv includes
absolute estimates, within-length contrasts, timing and scaling intervals.
""")
header('Long','Short','Δ Pearson','Δ RMS','Δ L2 %')
for s,c in paths:
    row(label[s],label[c],*[fmt(s,c,k) for k in ['delta_r','delta_rms','delta_L2_pct']])
for keys in [['log_r','per_cell_r','spec','loss'],['fc_r','direction','slope']]:
    header('Long minus short',*keys)
    for s,c in paths:
        row(label[s]+' − '+label[c],*[fmt(s,c,k) for k in keys])
header('Long / short','Core','Total','E2E','Peak allocated')
for s,c in paths:
    row(label[s]+' / '+label[c],*[fmt(s,c,k+'_scaling') for k in ['core','total','e2e']],
        f"{timing[s]['memory'][0]/timing[c]['memory'][0]:.3f}")
print('\n![Context scaling](pilot26/scaling.png)\n\n![Paired accuracy changes](pilot26/accuracy.png)')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#24364c',
                     'text.color':'#172c43','font.size':10})
colors=['#254c8b','#018573','#cd5d21']
legend=['Fused Dense','SSA 12.5%','SSA 12.5% to 6.25%']
fig,axes=plt.subplots(1,4,figsize=(13,3.8))
for i,(ax,title) in enumerate(zip(axes,['Core (ms)','Total attention (ms)','End-to-end (ms)','Peak allocated (GiB)'])):
    for (s,c),color,name in zip(paths,colors,legend):
        y=[times[k][0,i] if i<3 else timing[k]['memory'][0] for k in (c,s)]
        ax.plot([0,1],y,'o--' if s=='S6' else 'o-',color=color,lw=2,ms=6,label=name)
    ax.set_xticks([0,1],['524 kb','1 Mb'])
    ax.set_xlim(-.14,1.14)
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(axis='y',alpha=.25)
axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.16),ncol=3,frameon=False)
fig.suptitle('Single-window scaling on one L40S',x=.04,ha='left',fontsize=16,fontweight='bold')
fig.tight_layout()
fig.savefig(job/'scaling.png',dpi=180)
fig,axes=plt.subplots(2,4,figsize=(14,5.4))
for i,(ax,key,title) in enumerate(zip(axes.flat,['log_r','per_cell_r','spec','loss','fc_r','direction','slope','delta_r'],
    ['Log Pearson','Per-cell Pearson','Specificity','Loss','Log2FC Pearson','Direction (pp)','OLS slope','Context change r'])):
    if key!='delta_r':
        ax.axvline(0,color='#abb6bf',lw=1)
    for j,((s,c),color) in enumerate(zip(paths,colors)):
        v,l,h=ci.loc[(s,c,key)]
        ax.hlines(2-j,l,h,color=color,lw=2)
        ax.scatter(v,2-j,color=color,s=36)
    ax.set_yticks([2,1,0],legend if i%4==0 else [])
    ax.set_ylim(-.55,2.55)
    ax.set_title(title)
    ax.tick_params(axis='y',length=0)
    ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2))
    ax.locator_params(axis='x',nbins=4)
fig.suptitle('1 Mb minus 524 kb with paired 95% intervals  |  Last panel compares changes to Fused Dense',fontsize=14,fontweight='bold')
fig.tight_layout()
fig.savefig(job/'accuracy.png',dpi=180)
