import numpy as np,pandas as pd,sys,time,json,gc
from pathlib import Path
p=Path('../pilot31e')
V=pd.read_csv(p/'variants.tsv',sep='\t')
U=pd.read_csv('../pilot31b/variants.tsv',sep='\t')
np.testing.assert_array_equal(U.variant_id,np.load('../pilot42/adult.npz')['variant_id'])
def keys(x):return set(zip(x.Chromosome,x.gpos,x.Ref,x.Alt))
assert len(keys(V))==V.variant_id.nunique()==len(V)==836
assert len(keys(U))==U.variant_id.nunique()==len(U)==128
assert not (keys(V)&keys(U) or set(V.variant_id)&set(U.variant_id))
base=np.load(p/'matched.npz')
np.testing.assert_array_equal(base['variant_id'],V.variant_id)
np.testing.assert_array_equal(base['alleles'],['REF','ALT'])
print('confirmed 836 + 128, zero ID and allele overlap')
sys.path.insert(0,'../pilot41')
import benchmark as b
import torch
np.testing.assert_array_equal(base['states'],b.R.base['states'])
np.testing.assert_array_equal(np.load(p/'inputs.npz')['z'],b.R.inputs['z'])
b.layout.width=json.loads(Path('../pilot41/layouts.json').read_text())
assert b.layout.width.keys()==b.layout.ops.keys()
b.use_packed=False
b.use_tiles=True
rows=list(V.itertuples())
for mode in 'BD':
    b.setmode(mode)
    gc.collect();torch.cuda.empty_cache()
    for r in rows[:3]:b.forward(r)
    torch.cuda.synchronize()
    handles=b.hooks()
    vals=[];secs=[]
    for i,r in enumerate(rows):
        b.events=[]
        torch.cuda.synchronize()
        start=time.perf_counter()
        vals.append(b.forward(r))
        torch.cuda.synchronize()
        secs.append(time.perf_counter()-start)
        b.timing();b.events=None
        if (i+1)%128==0 or i==835:
            y=np.stack(vals,axis=1)
            assert np.isfinite(y).all()
            np.savez(mode+'.npz',y=y,seconds=secs,variant_id=base['variant_id'][:i+1],states=base['states'],alleles=base['alleles'])
            print(mode,i+1,np.mean(secs),np.sum(secs)/3600)
    for h in handles:h.remove()
    if mode=='D':
        np.testing.assert_array_equal(y[0],base['ssa'])
        print('C0 exact on 836 pairs')
np.savez_compressed('matched.npz',variant_id=base['variant_id'],states=base['states'],alleles=base['alleles'],methods=['Original','Fused','C0','C1','C2','C3'],y=np.stack([base['original'],np.load('B.npz')['y'][0],base['ssa'],*y[1:]]))
