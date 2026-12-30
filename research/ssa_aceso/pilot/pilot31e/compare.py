"""Render the locked B/C/D estimates without pooling the two cohorts."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from html import escape
import base64
def read(f):
    return pd.read_csv(f,sep='\t')
pilot=Path('../pilot31b')
files=[(pilot, pilot/'summary.tsv','../pilot31c/results.tsv','../pilot31c/quartiles.tsv','../pilot31d/summary.tsv'),
       (Path('.'),'B.tsv','results.tsv','quartiles.tsv','D.tsv')]
def collect(n,root,b,c,q,d):
    m=np.load(root/'matched.npz')
    v,t,s=[read(root/(i+'.tsv')) for i in ('variants','truth','states')]
    assert n==len(v)==len(set(m['variant_id'])) and np.array_equal(v.variant_id,m['variant_id'])
    assert np.array_equal(m['states'],s.block+'|'+s.state)
    assert set(t.variant_id)==set(v.variant_id)
    b,c,q,d=map(read,[b,c,q,d])
    out=[]
    def add(section,test,group,method,metric,count,est,lo=np.nan,hi=np.nan,note=''):
        out.append([n,section,test,group,method,metric,count,est,lo,hi,note])
    bins=np.digitize(abs(t.variant_id.str.split('_').str[1].astype(int)-t.TSS),[500,2000,10000,50000,200000])
    dist=['<0.5','0.5–2','2–10','10–50','50–200','≥200']
    print(n,'GTEx pairs',len(t),np.bincount(bins,minlength=6))
    def delta(x):return np.log2((x[:,1]+1e-4)/(x[:,0]+1e-4))
    for key in ('original','ssa'):
        z=np.load(root/(key+'.npz'))
        assert np.array_equal(m[key],z['y']) and np.array_equal(z['seconds'],m['seconds_'+key])
        np.testing.assert_allclose(delta(z['y']),m['delta_'+key],rtol=3e-7,atol=1e-7)
        for k,val in [('allocated GiB',z['peak']),('reserved GiB',z['reserved']),('timed GPU-h',z['seconds'].sum()/3600)]:
            add('Compute','L40S','Both',key,k,n,float(val))
    for key in ['REF','ALT','delta']:
        a,x=[(delta(m[model]) if key=='delta' else m[model][:,int(key=='ALT')]).astype(float).ravel() for model in ['archive','original']]
        for k,val in [('Pearson',np.corrcoef(a,x)[0,1]),('Relative L2',np.linalg.norm(a-x)/np.linalg.norm(a)),('Max abs',abs(a-x).max())]:
            add('Reproduction',key,'Both','Original vs archive',k,len(a),val)
    for r in b.itertuples():
        if r.comparison in ('REF','ALT','delta','latency'):
            timing=r.comparison=='latency'
            add('Compute' if timing else 'Fidelity',r.comparison,'Both','Paired' if timing else 'SSA',r.metric,n if timing else n*51,r.estimate,r.lower,r.upper)
        else:
            block,label,binid=r.comparison.split()
            count=len(t) if binid=='all' else int((bins==int(binid)).sum())
            test='all distances' if binid=='all' else dist[int(binid)]+' kb'
            add('GTEx slopes',test,block,label,r.metric,count,r.estimate,r.lower,r.upper)
    for r in c.itertuples():
        if r.section.startswith('Q'):
            z=q[(q.block==r.block)&(q.method==r.method)&(q.q==int(r.section[1]))].iloc[0]
            add('Magnitude with controls',r.section,r.block,r.method,r.metric,int(z.n),r.estimate,r.lo,r.hi,
                f'|Δ| {z.min_abs:.5g}–{z.max_abs:.5g}, {z.disagree:.0f} disagreements')
        else:
            add('Cell specificity',r.section,r.block,r.method,r.metric,n,r.estimate,r.lo,r.hi)
    for r in d.itertuples():
        section={'peak':'Peak effect','pair':'Magnitude without controls','gap':'Absolute gap','relative_gap':'Relative gap','overall':'Loss, all variants','incorrect':'Loss, incorrect only'}[r.section]
        count=int(r.pairs) if r.section=='pair' else r.variants
        note='' if not r.q else f'{r.lower:.5g}–{r.upper:.5g}'
        if r.section=='pair':note+=f' · {r.variants} variants'
        add(section,'Q'+str(r.q) if r.q else 'all',r.block,r.method,r.metric,count,r.estimate,r.lo,r.hi,note)
    return pd.DataFrame(out,columns='cohort analysis stratum block method metric n estimate low high detail'.split())
assert not set(np.load('matched.npz')['variant_id'])&set(np.load(pilot/'matched.npz')['variant_id'])
allrows=pd.concat([collect(n,*f) for n,f in zip([128,836],files)],ignore_index=True)
keys=['analysis','block','stratum','method','metric']
assert not allrows.duplicated(['cohort']+keys).any()
assert np.isfinite(allrows.estimate).all()
allrows.to_csv('comparison.tsv',sep='\t',index=False)
data=allrows.set_index(['cohort']+keys).sort_index()
colors=['#146699','#d35720']
fig,axes=plt.subplots(2,4,figsize=(14,6.8))
fig.subplots_adjust(left=.06,right=.977,top=.77,bottom=.145,hspace=.49,wspace=.32)
fig.text(.035,.92,'P31-E   |   Variant effects and cell-state ranking',fontsize=20,weight='bold',color='#1b3240')
fig.text(.035,.865,'SSA 12.5% versus Original ACESO   /   524 kb   /   Heart, left ventricle   /   Biological states only',fontsize=11)
fig.legend([Line2D([],[],marker=mk,color=c,lw=0,ms=8) for mk,c in zip(['o','D'],colors)],['Validation · 836','Pilot · 128'],loc='upper right',bbox_to_anchor=(.98,.967),ncol=2,frameon=False)
for row,block in enumerate(['fetal','adult']):
    for col,(section,title,metric) in enumerate([('Magnitude without controls','Sign by pair magnitude','sign'),('Absolute gap','Top 1 by absolute gap','top1'),('Peak effect','Top 1 by peak effect','top1'),('Peak effect','Rank ρ by peak effect','rank_rho')]):
        ax=axes[row,col]
        for j,n in enumerate([836,128]):
            x=np.arange(4)+(j-.5)*.18
            z=np.array([data.loc[(n,section,block,'Q'+str(q),'SSA',metric),['estimate','low','high']].values for q in range(1,5)],float)
            point,low,high=z.T
            ax.vlines(x,low,high,color=colors[j],lw=1.8)
            ax.scatter(x,point,color=colors[j],s=34,marker=['o','D'][j])
        ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#1b3240',pad=9)
        if col==0:ax.set_ylabel(block.capitalize(),weight='bold',fontsize=12)
        ax.set_xticks(range(4),['Q1','Q2','Q3','Q4'])
        ax.set_xlim(-.45,3.45)
        ax.set_ylim(.49 if col==0 else -.02,1.04)
        if col!=3:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dce5e8');ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,labelcolor='#33485a',labelsize=9)
fig.text(.035,.04,'Q1 is weakest. Original effects define quartiles within each cohort and age group. Bars show 95% intervals from 2,000 paired variant resamples.',fontsize=10)
fig.savefig('validation.pdf')
fig.savefig('validation.png',dpi=145)
plt.close(fig)
image=base64.b64encode(Path('validation.png').read_bytes()).decode()
html=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>P31-E · Independent variant validation</title>
<style>
body{font:15px/1.5 system-ui;color:#172e3b;max-width:1220px;margin:3em auto;padding:0 20px}
h1,h2{line-height:1.18}h1{letter-spacing:-1px}summary{font-weight:bold;font-size:18px;cursor:pointer;padding:12px 0;color:#146699}
details{border-top:1px solid #bbcdd4;padding:5px 0}section{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;text-align:left;border-bottom:1px solid #d4e0e6;white-space:nowrap}
th{background:#173449;color:white}td:nth-last-child(2){color:#095780;background:#eff8fc}td:last-child{color:#9a3d10;background:#fff7ef}
small{display:block;color:#526678}img{max-width:100%}p{max-width:92ch}
@media print{details>section{display:block!important}tr{break-inside:avoid}table{font-size:9px}body{padding:0;margin:0}th,td{padding:3px}}
</style><body><h1>Independent variant validation · Pilot 31-E</h1>
<p>Heart, left ventricle · GTEx v10, PIP ≥ 0.9 · Human ACESO Stage B 7,937 · 524,288 bp · 51 states · BF16 · forward REF and ALT. Counts are disjoint by variant. Genes and genomic windows may overlap.</p>''',
'<img alt="Sign agreement and ranking by quartile" src="data:image/png;base64,'+image+'">',
'''<p>Each cell shows the estimate [95% interval] and count. Fractions run from 0 to 1 for agreement and overlap. Each cohort uses 2,000 paired resamples of variants, carrying all states and GTEx rows. A dash indicates an ineligible distance bin. Reproduction checks and peak memory are measured directly.</p>
<p>SSA and archived predictions are compared with Original. For reproduction checks alone, the denominator is the archived prediction. GTEx differences are SSA minus Original. All quartiles are fixed within the cohort and developmental group. Q1 is lowest.</p>''']
def cell(r):
    if r is None:return '<td>—</td>'
    ci='' if pd.isna(r.low) else f' [{r.low:.5g}, {r.high:.5g}]'
    return '<td>'+f'{r.estimate:.6g}'+ci+'<small>n = '+str(int(r.n))+'  '+escape(r.detail)+'</small></td>'
notes={
'Compute':'Latency is in seconds per REF/ALT pair. Timed GPU-hours exclude setup and warmup.',
'Reproduction':'Original compared with the archived predictions. Counts are variant–state pairs.',
'Fidelity':'All 51 states. Counts are variant–state pairs. Delta is the log₂ ratio after adding 0.0001 to each allele.',
'GTEx slopes':'Counts are variant–gene pairs. Matched states use the heart group. Only matched distance bins with at least 30 rows are included. Distances to transcription start sites are in kb.',
'Magnitude with controls':'Counts are variant–state pairs. The range is the observed absolute Original effect. Disagreements count opposite or unequal signs.',
'Cell specificity':'Counts are variants. Centering subtracts the within-variant mean across biological states. Ranking uses absolute uncentered effects. Top-k is intersection size divided by k.',
'Peak effect':'Counts are variants. Ranges give quartiles of the maximum absolute Original effect. The sign metric averages across biological states.',
'Magnitude without controls':'Counts are variant–state pairs. Each variant can contribute to multiple quartiles. The number of unique variants is listed separately.',
'Absolute gap':'Counts are variants. Gap is the difference in the two largest absolute Original effects.',
'Relative gap':'Counts are variants. Gap is divided by the maximum absolute Original effect.',
'Loss, all variants':'Counts are variants. Loss is the Original peak minus the absolute Original effect at the selected state. Relative loss divides this difference by the peak.',
'Loss, incorrect only':'Counts include only the misses of each method. These subsets can differ.'}
for section,note in notes.items():
    subset=allrows[allrows.analysis==section]
    html.extend(['<details open><summary>'+escape(section)+'</summary><p>'+note+'</p><section><table><thead><tr><th>Group</th><th>Stratum</th><th>Method</th><th>Metric</th><th>Validation · 836</th><th>Pilot · 128</th></tr></thead><tbody>'])
    for key,g in subset.groupby(keys,sort=False):
        rec={r.cohort:r for r in g.itertuples()}
        html.append('<tr>'+''.join('<td>'+escape(str(k).replace('_',' '))+'</td>' for k in key[1:])+cell(rec.get(836))+cell(rec.get(128))+'</tr>')
    html.append('</tbody></table></section></details>')
Path('report.html').write_text(''.join(html)+'</body></html>',encoding='utf-8')
print('Report rows',len(allrows))
