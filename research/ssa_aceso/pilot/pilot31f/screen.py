import hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
rows=[];scores=[];seen=set()
for cohort,n,sha in [('b',128,'39afb274193e103757959f16aad9c53be19c5cd5708c132072184c599f771b77'),('e',836,'03c126fc5ad9d4dbc7c4eaa840242e8d953a0b3fc1d25eb668047bf37f3e53fb')]:
    p=Path('../pilot31'+cohort)
    assert hashlib.sha256((p/'matched.npz').read_bytes()).hexdigest()==sha
    m=np.load(p/'matched.npz')
    s=pd.read_csv(p/'states.tsv',sep='\t')
    assert np.array_equal(s.block+'|'+s.state,m['states'])
    assert n==len(set(m['variant_id'])) and seen.isdisjoint(m['variant_id'])
    seen.update(m['variant_id'])
    I=np.vstack((np.arange(n),np.random.default_rng(0).integers(n,size=(2000,n))))
    def add(k,metric,values):
        l,h=np.percentile(values[1:],[2.5,97.5])
        rows.append([n,block,k,metric,values[0],l,h])
        print(n,block,k,metric,'%.6g [%.6g,%.6g]'%(values[0],l,h))
    for block in ['fetal','adult']:
        ix=((s.block==block)&s.group.ne('control')).to_numpy()
        assert ix.sum()==(24 if block=='fetal' else 23)
        x,y=[np.abs(m['delta_'+name][:,ix]).max(1).astype(float) for name in ['original','ssa']]
        scores.append(pd.DataFrame(dict(n=n,block=block,variant=m['variant_id'],original=x,ssa=y,original_rank=rankdata(-x),ssa_rank=rankdata(-y))))
        X,Y=x[I],y[I]
        a,b=[rankdata(z,axis=1)-(n+1)/2 for z in (X,Y)]
        add(0,'spearman',(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1)))
        # Resample paired occurrences. Stable order makes duplicate copies interchangeable.
        A,B=[np.argsort(-z,axis=1,kind='stable') for z in (X,Y)]
        for pct in (1,5,10):
            k=(n*pct+99)//100
            hit=np.zeros(X.shape,bool)
            np.put_along_axis(hit,A[:,:k],True,axis=1)
            best=np.take_along_axis(X,A[:,:k],1).mean(1)
            selected=np.take_along_axis(X,B[:,:k],1).mean(1)
            add(k,'recall',np.take_along_axis(hit,B[:,:k],1).mean(1))
            add(k,'absolute',best-selected)
            add(k,'relative',(best-selected)/best)
pd.DataFrame(rows,columns=['n','block','k','metric','estimate','lo','hi']).to_csv('screen.tsv',sep='\t',index=False)
pd.concat(scores).to_csv('scores.tsv',sep='\t',index=False)
