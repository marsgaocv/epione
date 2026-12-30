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
import hashlib
pilot=Path(os.environ['GROUP_HOME'])/'marsgao/epione_results/p31b-57329473'
assert hashlib.sha256((pilot/'matched.npz').read_bytes()).hexdigest()=='39afb274193e103757959f16aad9c53be19c5cd5708c132072184c599f771b77'
old=np.load(pilot/'matched.npz')
ids=set(old['variant_id'])
assert ids==set(pd.read_csv(pilot/'variants.tsv',sep='\t').variant_id)==set(a.iloc[np.random.default_rng(0).choice(len(a),128,replace=False)].variant_id)
assert np.array_equal(old['states'],states.block+'|'+states.state)
assert np.array_equal(z,np.load('../pilot31b/inputs.npz')['z'])
sel=a[~a.variant_id.isin(ids)]
new=set(sel.variant_id)
assert len(ids)==128 and len(new)==len(sel)==836 and not new&ids and new|ids==set(a.variant_id)
def keys(items):return {tuple(t.split('_')[:4]) for t in items}
assert not keys(new)&keys(ids)
print('P31B',len(ids),'holdout',len(new),'ID overlap',len(ids&new),'coordinate and allele overlap',len(keys(ids)&keys(new)),'truth pairs',d.variant_id.isin(new).sum())
sel.to_csv('variants.tsv',sep='\t',index=False)
d[d.variant_id.isin(sel.variant_id)].to_csv('truth.tsv',sep='\t',index=False)
states.to_csv('states.tsv',sep='\t',index=False)
np.savez('inputs.npz',z=z,archive=y[sel.index])
print('verified',len(sel))
