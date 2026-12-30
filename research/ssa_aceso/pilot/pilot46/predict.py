import sys,os,json,time,hashlib
from pathlib import Path
sys.path.append('../pilot41')
import mouse as m
from mouse import R,torch,np
d=np.load('r1.npz')
assert all('_rep1#' in s for s in d['ids'])
emb=R.pd.read_parquet(Path(os.environ['EPIONE_ROOT'])/'gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet').set_index('obs_names')
z=torch.as_tensor(np.vstack(emb.loc[d['ids'],'embedding'].values),device='cuda',dtype=torch.float32)
R.n=len(z)
g=np.repeat(np.arange(16),d['n'])
R.groups=torch.tensor(np.eye(16)[g]*30000/d['d'],device='cuda',dtype=torch.float64)
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    R.params=[R.model.forward_cell_embs_only(t[None]) for t in z.split(2048)]
m.layout.width=json.loads(Path('../pilot41/layouts.json').read_text())
assert m.layout.width.keys()==m.layout.ops.keys()
rows=R.pd.read_csv('regions.tsv',sep='\t')
assert len(rows)==64
result=[]
start=time.time()
for i,r in enumerate(rows.itertuples()):
    m.setmode('A')
    vals=[m.forward(r)[0]]
    for mode in 'BD':
        m.setmode(mode)
        local={}
        y=m.forward(r,log=local)
        assert m.use_tiles and not m.use_packed
        m.setmode(mode,True)
        for k,p in enumerate(y):
            R.candidate=k
            full={}
            ref=m.forward(r,True,full)[0]
            assert full.keys()==local.keys()
            for name,a in full.items():
                v=local[name][2*k:2*k+2]
                if not torch.equal(a,v):
                    raise ValueError((i,mode,k,name,(a.float()-v.float()).abs().max().item()))
            np.testing.assert_array_equal(ref,p)
            vals.append(p)
    assert all(R.checked) and all(R.changed) and len(R.changed)==6
    R.checked.clear();R.changed.clear()
    result.append(vals)
    print(i,'exact',len(local),time.time()-start,torch.cuda.max_memory_allocated()/2**30)
p=np.asarray(result)
assert p.shape==(64,6,16) and np.isfinite(p).all()
error=(p[:,2:]-d['y'][:,None])**2
shared=error.mean(2).argmin(1)
specific=error.argmin(1)
np.savez('frozen.npz',p=p,shared=shared,specific=specific)
for file in ['regions.tsv','r1.npz','frozen.npz']:
    print(hashlib.sha256(Path(file).read_bytes()).hexdigest(),file)
