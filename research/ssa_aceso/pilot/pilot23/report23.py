"""Build the measured frontier and separately labeled interpolations."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages

job=Path(sys.argv[1]).resolve()
root=job.parent
out=Path(__file__).resolve().parent
ids={18:57150432,19:57157731,20:57167622,22:57177611,23:int(job.name.split('-')[1])}
dirs={k:root/f'run-{i}' for k,i in ids.items()}
def load(d):
    return list(map(json.loads,(d/'metrics.jsonl').read_text().splitlines()))
logs={k:load(d) for k,d in dirs.items()}
for k in logs:
    assert logs[k][-1].get('unchanged')
    assert 'L40S' in logs[k][0]['gpu']
    assert logs[k][0]['torch']==logs[23][0]['torch']
    assert np.load(dirs[k]/'totals.npz')['windows']==610
def index(event):
    return {(k,e['method']):e for k in logs for e in logs[k] if e['event']==event}
timing=index('timing')
validation=index('validation')
fc={k:pd.read_csv(d/'fc.tsv',sep='\t') for k,d in dirs.items()}
for frame in fc.values():
    np.testing.assert_allclose(frame.Fused,fc[18].Fused,atol=1e-12,rtol=0)
labels=pd.read_csv(dirs[20]/'panel.tsv',sep='\t').logFC.to_numpy()
assert len(labels)==1228
standard=np.load(dirs[20]/'standard.npz')
ref=standard['Fused'].astype(float)
assert ref.shape==(64,6144,64)
energy=np.sum(ref*ref)
methods=['Local','Local + Gist','SSA']
dense='Fused Dense'
rows=[]

def add(method,k,src,key,pred,evalsrc=None,evalkey=None):
    e=src if evalsrc is None else evalsrc
    a=key if evalkey is None else evalkey
    v=validation[e,a]
    m=v['metrics']
    err=100*np.sqrt(np.sum((pred-ref)**2)/energy)
    if 'error' in v:
        np.testing.assert_allclose(err,100*v['error'])
    if 'rel' in v and e!=18:
        np.testing.assert_allclose(err,100*v['rel'][-1],atol=1e-5)
    x=fc[e][a].to_numpy()
    t=timing[src,key]
    base=timing[src,'Fused']
    record=np.load(dirs[src]/(key+'.npz'))
    assert record['ms'].shape==(64,)
    np.testing.assert_allclose(record['ms'].mean(),t['ms'])
    rows.append(dict(method=method,density=k*100/64,tokens=k*64,gists=0 if method in (dense,'Local') else 64-k,
        error=err,log=m['val_pearson_log'],cell=m['val_pearson_per_cell'],spec=m['val_spec_r'],
        dev=np.corrcoef(x,labels)[0,1],direction=100*np.mean(np.sign(x)==np.sign(labels)),slope=np.polyfit(labels,x,1)[0],
        core=t['parts'][0],attention=sum(t['parts']),e2e=t['ms'],sd=t['sd'],peak=t['memory'][0],
        reserved=t['memory'][1],fused_ms=base['ms'],speed=base['ms']/t['ms'],cost=100*t['ms']/base['ms'],
        timing_job=ids[src],quality_job=ids[e]))

add(dense,64,23,'Fused',ref,19)
for k in (4,8,16,32):
    for method in methods:
        key=method.replace(' + ','')
        if k==8:
            pred=np.load(dirs[22]/'LocalGist.npy') if key=='LocalGist' else standard[key]
            if key=='SSA':
                add(method,k,18,'SSA12.5',pred,19,'SSA')
            else:
                add(method,k,22,key,pred,22 if key=='LocalGist' else 19)
        else:
            name=f'{key}_{k}'
            pred=np.load(job/(name+'.npy'))
            if key=='SSA':
                # Pilot 18 provides developmental predictions, timing and standard metrics.
                s='SSA'+format(k*100/64,'g')
                assert validation[18,s]['metrics']==validation[23,name]['metrics']
                add(method,k,18,s,pred,18)
                np.testing.assert_allclose(rows[-1]['error'],100*validation[23,name]['error'])
            else:
                add(method,k,23,name,pred)
df=pd.DataFrame(rows)
assert len(df)==13 and df.notna().all().all()
df.to_csv(out/'measurements.csv',index=False)

def front(d,x,y):
    sign=1 if y=='error' else -1
    a=d.sort_values([x,y],ascending=[True,sign==1])
    score=sign*a[y]
    return a[score<score.cummin().shift(fill_value=np.inf)]

costs=['density','core','attention','e2e','cost']
metrics=['error','log','cell','spec','dev','direction','slope']
pd.concat([front(df,x,y).assign(budget=x,metric=y) for x in costs for y in metrics]).to_csv(out/'frontiers.csv',index=False)
# Matched upper budgets (no interpolation) and within-range interpolation on
# the sparse method's measured error frontier. No fictitious dense endpoint.
at_cost=[]
at_error=[]
for x in ['tokens','core','attention','e2e','cost']:
    for method in methods:
        f=front(df[df.method==method],x,'error')
        for a in df[df.method=='SSA'].itertuples():
            budget=getattr(a,x)
            feasible=f[f[x]<=budget]
            best=feasible.iloc[-1] if len(feasible) else None
            at_cost.append(dict(axis=x,budget=budget,SSA_tokens=a.tokens,method=method,
                measured_error=np.nan if best is None else best.error,
                measured_tokens=np.nan if best is None else best.tokens,
                interpolated_error=np.interp(budget,f[x],f.error,left=np.nan,right=np.nan)))
            hit=f[f.error<=a.error]
            at_error.append(dict(axis=x,target=a.error,SSA_tokens=a.tokens,method=method,
                minimum_tested=np.nan if hit.empty else hit.iloc[0][x],
                interpolated=np.interp(a.error,f.error[::-1],f[x][::-1],left=np.nan,right=np.nan)))
pd.DataFrame(at_cost).to_csv(out/'matched_cost.csv',index=False)
pd.DataFrame(at_error).to_csv(out/'matched_error.csv',index=False)

colors={'Local':'#b15300','Local + Gist':'#117d76','SSA':'#5147c6',dense:'#233043'}
markers=dict(zip(methods+[dense],['s','^','o','D']))
titles={'density':'Raw token density (%)','core':'Attention core (ms)','attention':'Total attention (ms)',
        'e2e':'End-to-end (ms)','cost':'End-to-end (% of same-job Fused)'}
ytitles={'error':'Relative L2 error (%)  ↓','log':'ATAC Log Pearson  ↑','dev':'Developmental log2FC r  ↑',
         'cell':'Per-cell Pearson  ↑','spec':'Specificity r  ↑','direction':'Direction accuracy (%)  ↑',
         'slope':'OLS slope  ↑'}
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#bac5d1','axes.labelcolor':'#213044',
                     'xtick.color':'#415369','ytick.color':'#415369','text.color':'#15273e',
                     'axes.formatter.useoffset':False,'pdf.fonttype':42})
def draw(ax,x,y):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e1e7f0',lw=.75)
    for method in methods+[dense]:
        part=df[df.method==method].sort_values(x)
        ax.plot(part[x],part[y],c=colors[method],marker=markers[method],lw=1.25,
                markersize=6,mec='white',mew=.6,zorder=3)
    ff=front(df,x,y)
    ax.scatter(ff[x],ff[y],s=116,facecolors='none',edgecolors='#162638',lw=.85,zorder=4)
    if x in ('density','attention','core'):
        ax.set_xscale('log',base=2)
        ticks={'density':[6.25,12.5,25,50,100],'attention':[14,16,18,20,22],
               'core':[1,2,4,8]}[x]
        ax.set_xticks(ticks,[f'{i:g}' for i in ticks])
        ax.minorticks_off()
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=.09,y=.16)
    ax.set_xlabel(titles[x],labelpad=6)
    ax.set_title(ytitles[y],loc='left',fontweight='bold',fontsize=11,pad=8)
    ax.tick_params(length=2,labelsize=9)

legend=[Line2D([],[],color=colors[n],marker=markers[n],lw=1.5 if n!=dense else 0,label=n)
        for n in methods+[dense]]+[Line2D([],[],color='#162638',marker='o',ms=9,mfc='none',lw=0,label='Pareto point')]
def page(pdf,axes,ys,title,file):
    fig,arr=plt.subplots(len(ys),len(axes),figsize=(4.5*len(axes),3*len(ys)+1.6),squeeze=False)
    fig.subplots_adjust(left=.084,right=.98,top=1-1.4/fig.get_figheight(),bottom=1.20/fig.get_figheight(),
                        wspace=.32,hspace=.59)
    fig.text(.04,1-.38/fig.get_figheight(),title,fontsize=18,weight='bold')
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.035,1-.52/fig.get_figheight()),ncol=5,frameon=False)
    for row,y in zip(arr,ys):
        for ax,x in zip(row,axes):
            draw(ax,x,y)
    fig.text(.04,.21/fig.get_figheight(),'Lower cost is left. Lines connect measurements only. Rings mark non-dominated points within each panel.\n'
             'L40S, batch 1, 524,288 bp. Latencies span three jobs. Small differences can reflect job variation.',fontsize=9,color='#465d75')
    pdf.savefig(fig)
    fig.savefig(out/(file+'.png'),dpi=165)
    plt.close(fig)

with PdfPages(out/'pareto.pdf') as pdf:
    page(pdf,['density','attention','e2e'],['error','log','dev'],'Pilot 23    /    Fidelity and accuracy','pareto')
    page(pdf,['density','attention','e2e'],['cell','spec','direction','slope'],'Pilot 23    /    Additional validation metrics','accuracy')
    page(pdf,['core','cost'],['error','log','dev'],'Pilot 23    /    Core time and within-job cost','relative')
print(df[['method','density','error','core','attention','e2e','speed']].round(4).to_string(index=False))
