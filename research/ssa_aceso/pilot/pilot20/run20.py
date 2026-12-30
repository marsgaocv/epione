"""Evaluate Pilot 19 and masked Fused Dense on the frozen panels."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot19'))
import run19 as p
from run19 import r, ev, setup, infer, replace, LOG, cuda
from masked import masked

prior = r.OUT.parent/'run-57157731'
radii = (16,32,64,128,256)
p.methods.update({k:f'R{k}' for k in radii})
methods = {i:p.methods[i] for i in (0,1,2,4,*radii)}
oldcore = p.core


def distance_core(q,k,v,b,dtype,mode,layer,state):
    if mode.startswith('R') and mode[1:].isdigit():
        return masked(q,k,v,b,dtype,int(mode[1:]),state.errors)
    return oldcore(q,k,v,b,dtype,mode,layer,state)


def standard(model,ds,ids):
    previous = {e['method']:e['metrics'] for e in map(json.loads,(prior/'metrics.jsonl').read_text().splitlines())
                if e['event']=='validation'}
    data = {name:[] for name in [*methods.values(),'target']}
    for i in range(256,320):
        x,rc,y,z = ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        data['target'].append(y[None].cpu())
        x,z = x.T[None].cuda(),z[None].cuda()
        p.state.routes.clear()
        p.select(i-256)
        for d,name in methods.items():
            p.state.errors = [] if i==256 and d in radii else None
            with replace(model,d):
                out = infer(model,x,z)
            assert out.shape==(1,6144,64) and torch.isfinite(out).all()
            data[name].append(out.cpu())
            if p.state.errors is not None:
                assert len(p.state.errors)==9
                r.record('mask_check',kb=d,errors=p.state.errors)
        if i==256 or (i+1)%16==0:
            r.record('standard',windows=i-255)
    truth = [y.cuda() for y in data['target']]
    for name,values in data.items():
        if name!='target':
            m = p.metrics([x.cuda() for x in values],truth)
            r.record('validation',method=name,metrics=m)
            if name in previous:
                assert m==previous[name],(name,m,previous[name])
    np.savez(r.OUT/'standard.npz',**{k:torch.cat(v).numpy() for k,v in data.items()})


def developmental(model):
    from run19 import state as pstate
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    z,sizes,_ = ev.panel()
    n = sum(sizes)
    fa = ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = ev.F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(len(methods),16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(len(methods),len(peaks),2,device='cuda')
    torch.cuda.reset_peak_memory_stats()
    start = r.now()
    old = np.load(prior/'totals.npz')
    assert old['windows']==610
    sums[:4] = torch.as_tensor(old['sums'][[0,1,2,4]])
    acc[:4] = torch.as_tensor(old['acc'][[0,1,2,4]])
    peaks['bins'] = [(e-1-wins.loc[w,'start'])//32-(a-wins.loc[w,'start'])//32+1
                     for a,e,w in zip(peaks.start,peaks.end,peaks.wi)]
    peaks[['wi','bins','logFC']].to_csv(r.OUT/'panel.tsv',sep='\t',index=False)
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        pstate.routes.clear()
        for m,d in enumerate(methods):
            if d not in radii:
                continue
            with replace(model,d):
                plain=[]
                for strand,xs in enumerate((x,x[::-1,::-1].copy())):
                    pstate.sample = (64+2*j+strand)
                    _,_,base=ev.strand(model,ev.weights(model,z),xs,n)
                    plain.append(base)
                slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
                p=((plain[0]+plain[1].flip(-1))*.5).clamp_min_(1e-8)*seq
                sums[m]+=p.sum(-1)@mat
                for ix,g,lo,hi in slices:
                    acc[m,ix]=p[:,lo:hi].sum(-1)@mat[:,g:g+2]
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/'totals.npz',windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    A,S = acc.cpu().numpy(),sums.cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=list(methods.values())).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    oldfc = pd.read_csv(prior/'fc.tsv',sep='\t')
    np.testing.assert_allclose(fc[:4].T,oldfc[list(methods.values())[:4]].values,atol=1e-12)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert 'L40S' in cuda.get_device_name()
    ds,ids,_ = setup()
    assert (prior/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(prior/'cell_indices.npy'))
    model = r.frozen()
    assert len(model.ag.tower.blocks)==9
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('setup',gpu=cuda.get_device_name(),torch=torch.__version__,radii=radii)
    p.state.rng = torch.Generator(device='cuda')
    p.core = distance_core
    standard(model,ds,ids)
    del ds
    developmental(model)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
