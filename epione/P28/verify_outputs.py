"""Check P28 outputs without changing the training logs or running inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def check(job,previous,arm,log,peaks):
    def events(k):
        return [v for v in log if v['event']==k]
    assert events('config')[0]['arm']==arm
    assert events('checkpoint')[0]['step']==4000
    assert events('checkpoint')[0]['md5']=='4d8d707380e201ef92e5336fe352a3ac'
    assert events('baseline')[0]['exact']
    assert [v['step'] for v in events('inference')]==[0,1000]
    assert [v['step'] for v in events('eval')]==[0,100,250,500,1000]
    assert [v['step'] for v in events('train')]==list(range(1,1001))
    assert [v['step'] for v in events('gradients')]==[1,2,100,200,250,500,1000]
    for g in events('gradients'):
        norms=np.array(list(g['norms'].values()))
        assert len(norms)==80 and np.isfinite(norms).all() and norms.min()>0
    assert events('trained')[0]['changed']==80 and events('trained')[0]['paired']==3990
    for f in ('windows.tsv','panel.tsv','cell_indices.npy'):
        assert (previous/f).read_bytes()==(job/f).read_bytes()
    np.testing.assert_array_equal(np.load(previous/'pred-0.npy',mmap_mode='r'),np.load(job/'pred-0.npy',mmap_mode='r'))
    types=['Cardiomyocytes','Endothelium','Erythroid1','Gut','Paraxial_mesoderm',
           'Pharyngeal_mesoderm','Spinal_cord','Surface_ectoderm']
    idx=np.array([2*types.index(t) for t in peaks.celltype])
    with np.load(job/'totals.npz') as totals:
        assert totals['windows']==events('progress')[-1]['windows']==610
        a,s=totals['acc'][0],totals['sums'][0]
        assert a.shape==(1228,2) and s.shape==(16,) and (s>0).all()
        fc=np.log2((a[:,1]/s[idx+1]+1e-12)/(a[:,0]/s[idx]+1e-12))
    assert np.isfinite(fc).all()
    np.testing.assert_allclose(fc,pd.read_csv(job/'fc.tsv',sep='\t')['after'],rtol=0,atol=1e-12)
    if log[-1]['event']=='verified':
        assert log[-1]['arm']==arm and log[-1]['unchanged']
        return events('developmental')[0]['elapsed']
    # Only handle the known post-write exception in the already-launched jobs.
    trace=Path(str(job)+'-p28.log').read_text()
    assert log[-1]['event']=='progress' and "unsupported operand type(s) for /" in trace and "base/'panel.tsv'" in trace
    print(job,'verified saved endpoints independently. Approximate development time from cells to final progress.')
    return events('progress')[-1]['seconds']-events('cells')[-1]['seconds']
