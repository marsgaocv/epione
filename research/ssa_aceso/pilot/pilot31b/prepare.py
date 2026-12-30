import os, tarfile, io, pysam
from pathlib import Path
import numpy as np, pandas as pd
D=Path(os.environ['ACESO_DATA'])
fa=pysam.FastaFile(os.environ['ACESO_EXTERNAL']+'/genome/hg38/hg38.fa')
t=tarfile.open(D/'reproduction_archive/epione_paper_project_fig3_fig6.tar','r:')
def read(name):
    return io.BytesIO(t.extractfile('./project/paper/fig4/results/'+name).read())
def frame(name): return pd.read_csv(read(name+'.tsv'),sep='\t')
def array(name): return np.load(read(name+'.npy'))
states=pd.concat([frame('human_states/states_'+s).assign(block=s) for s in ['fetal','adult']],ignore_index=True)
z=np.concatenate([array('human_states/z_'+s+'_v2') for s in ['fetal','adult']])
assert z.shape==(51*64,516) and np.isfinite(z).all() and (states.n_used==64).all()
prefix='eqtl_via_atac/aceso_v2_C.all50.'
v=pd.concat([frame(prefix+f'variants{i}of4') for i in range(4)],ignore_index=True)
y=np.concatenate([array(prefix+f'raw{i}of4') for i in range(4)])
assert y.shape==(19523,2,51) and v.variant_id.is_unique
q=next((D/'data/bolero_encode/hf/qtl/gtex/GTEx_v10_eQTL_borzoi_region').glob('Heart_Left_Ventricle.*feather'))
d=pd.read_feather(q,columns=['variant_id','pip','slope','TSS'])
d=d[(d.pip>=.9)&np.isfinite(d.slope)]
a=v[v.variant_id.isin(d.variant_id)&np.isfinite(y).all((1,2))].sort_values('variant_id')
print('high pip unique, eligible',d.variant_id.nunique(),len(a))
for r in a.itertuples():
    c,p,ref,alt=r.variant_id.split('_')[:4]
    assert (c,int(p)-1,ref,alt)==(r.Chromosome,r.gpos,r.Ref,r.Alt)
    assert c.startswith('chr') and fa.fetch(c,r.gpos,r.gpos+1).upper()==ref and ref!=alt
sel=a.iloc[np.random.default_rng(0).choice(len(a),128,replace=False)].sort_values('variant_id')
sel.to_csv('variants.tsv',sep='\t',index=False)
d[d.variant_id.isin(sel.variant_id)].to_csv('truth.tsv',sep='\t',index=False)
states.to_csv('states.tsv',sep='\t',index=False)
np.savez('inputs.npz',z=z,archive=y[sel.index])
print('verified',len(sel))
