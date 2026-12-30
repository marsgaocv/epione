import numpy as np,pandas as pd,os,hashlib
from pathlib import Path
from epione.models.scooby._targets import FragmentInsertionReader
from scipy.stats import pearsonr
D=Path(os.environ['EPIONE_ROOT'])/'gse205117'
cells=pd.read_csv(D/'rna/cells.tsv.gz',sep='\t',index_col=0)
types='Cardiomyocytes Endothelium Erythroid1 Gut Paraxial_mesoderm Pharyngeal_mesoderm Spinal_cord Surface_ectoderm'.split()
w=pd.read_csv('../pilot10/windows.bed',sep='\t',names=['chrom','start','end','fold'])
assert w.fold.eq('fold4').all() and (w.end-w.start).eq(196608).all()
coords=set(zip(w.chrom,w.start))
w=w.loc[[(c,s-196608) in coords and (c,s+196608) in coords for c,s in zip(w.chrom,w.start)]].reset_index(drop=True)
assert len(w)==1260
def read(w,j):
    arr=np.zeros((len(w),16,64))
    ids=[None]*16
    depth=np.zeros(16)
    for a,stage in enumerate(['E8.0','E8.75']):
        sample=stage+'_rep'+str(j)
        df=cells.loc[(cells['sample']==sample)&cells.celltype.isin(types)]
        path,=(D/'data').glob('*_'+sample+'_ATAC_fragments.tsv.gz')
        reader=FragmentInsertionReader(str(path),[s.split('#')[1] for s in df.index])
        gr=[np.flatnonzero(df.celltype.values==t) for t in types]
        for k,g in enumerate(gr):
            ids[2*k+a]=df.index[g].tolist()
            depth[2*k+a]=df.iloc[g].nFrags_atac.sum()
        for i,r in enumerate(w.itertuples()):
            arr[i,a::2]=reader.pseudobulk(r.chrom,int(r.start)+97280,int(r.start)+99328,gr,scale=1.)
    sizes=np.array(list(map(len,ids)))
    assert sizes.min()>=57
    return arr,arr.sum(-1)*.05*30000/depth,sizes,depth,np.array(sum(ids,[]))
raw,y,n,d,ids=read(w,1)
quota=w.groupby('chrom').size()*64/len(w)
q=quota.astype(int)
q.loc[(quota-q).nlargest(64-q.sum()).index]+=1
w['coverage']=raw.sum((1,2))
sel=pd.concat([g.nlargest(int(q[c]),'coverage') for c,g in w.groupby('chrom')])
ix=sel.index
assert len(ix)==64 and sel.coverage.min()>0
sel.to_csv('regions.tsv',sep='\t',index=False)
np.savez('r1.npz',raw=raw[ix],y=y[ix],n=n,d=d,ids=ids)
print('frozen regions',hashlib.sha256(Path('regions.tsv').read_bytes()).hexdigest())
b,z,n2,d2,_=read(sel,2)
np.savez('r2.npz',raw=b,y=z,n=n2,d=d2)
for f in (lambda x:x,lambda x:x-x.mean(1,keepdims=True),lambda x:x[:,1::2]-x[:,::2]):
    print('concordance',pearsonr(f(y[ix]).ravel(),f(z).ravel())[0])
for t in [raw[ix],b]:print('coverage',t.sum(),np.median(t.sum(-1)),(t.sum(-1)==0).mean())
