"""Pilot 24. Official mouse Axis-Contrast weights and Pilot 23 inference."""
from pathlib import Path
import hashlib
import os
import sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot23'))
from run23 import core, p as runner, r, cuda, setup, replace, infer, metrics
from run19 import ev, select, state

methods={0:'Fused',8:'Local_8',72:'LocalGist_8',136:'SSA_8',132:'SSA_4'}
old=r.OUT.parent/'run-57181216'


def load_axis():
    path=r.CK.parent/'decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt'
    digest=hashlib.md5(path.read_bytes()).hexdigest()
    assert digest=='4d8d707380e201ef92e5336fe352a3ac'
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['step']==4000 and len(ck['model'])==156
    backbone=r.hf_hub_download(os.environ['AG_REPO'],'model_all_folds.safetensors',
                               revision=os.environ['AG_REVISION'])
    model=r.aceso.build_decoder(512,device='cuda',backbone='alphagenome',checkpoint=backbone)
    keys={n for n,v in model.named_parameters() if v.requires_grad}
    assert set(ck['model'])==keys
    assert not model.load_state_dict(ck['model'],strict=False).unexpected_keys
    model.requires_grad_(False).eval()
    for name,value in ck['model'].items():
        assert torch.equal(model.get_parameter(name).cpu(),value)
    assert len(model.ag.tower.blocks)==9
    fingerprint=r.fingerprint(model)
    r.record('checkpoint',file=path.name,md5=digest,step=ck['step'],tensors=len(keys),
             fingerprint=fingerprint,gpu=cuda.get_device_name(),torch=torch.__version__)
    return model,fingerprint


def standard(model,samples):
    truth=[y.cuda() for _,_,y in samples]
    arrays={'target':torch.cat(truth).cpu().numpy()}
    for d,name in methods.items():
        with replace(model,d):
            preds=[infer(model,x.cuda(),z.cuda()) for x,z,_ in samples]
        arrays[name]=torch.cat(preds).cpu().numpy()
        assert arrays[name].shape==(64,6144,64) and np.isfinite(arrays[name]).all()
        arrays[name+'_loss']=torch.stack([r.loss(a,b) for a,b in zip(preds,truth)]).cpu().numpy()
        r.record('validation',method=name,metrics=metrics(preds,truth))
    np.savez(r.OUT/'standard.npz',**arrays)


def developmental(model,baseline):
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    peaks[['wi','logFC']].to_csv(r.OUT/'panel.tsv',sep='\t',index=False)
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
    if not baseline:
        old_axis=np.load(r.OUT/'baseline.npz')
        assert old_axis['windows']==610
        sums[0]=torch.as_tensor(old_axis['sums'][0])
        acc[0]=torch.as_tensor(old_axis['acc'][0])
    output='baseline.npz' if baseline else 'totals.npz'
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        state.routes.clear()
        for m,d in enumerate(methods):
            if (d==0)!=baseline:
                continue
            with replace(model,d):
                plain=[]
                for strand,xs in enumerate((x,x[::-1,::-1].copy())):
                    select(64+2*j+strand)
                    _,_,base=ev.strand(model,ev.weights(model,z),xs,n)
                    plain.append(base)
                slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
                p=((plain[0]+plain[1].flip(-1))*.5).clamp_min_(1e-8)*seq
                sums[m]+=p.sum(-1)@mat
                for ix,g,lo,hi in slices:
                    acc[m,ix]=p[:,lo:hi].sum(-1)@mat[:,g:g+2]
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',baseline=baseline,windows=j+1,peak=r.peak())
            np.savez(r.OUT/output,windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    limit=1 if baseline else len(methods)
    A,S = acc[:limit].cpu().numpy(),sums[:limit].cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    if baseline:
        previous=pd.read_csv(ev.HERE/'fc.tsv',sep='\t').Contrast.to_numpy()
        y=peaks.logFC.to_numpy()
        before=float(np.corrcoef(previous,y)[0,1])
        after=float(np.corrcoef(fc[0],y)[0,1])
        agreement=float(np.corrcoef(previous,fc[0])[0,1])
        r.record('reference',archived=before,fused=after,delta=after-before,agreement=agreement,
                 max_abs_fc=float(abs(fc[0]-previous).max()),windows=610,peaks=len(y))
        assert abs(before-.5665456)<1e-6 and abs(after-before)<.001 and agreement>.999
        np.save(r.OUT/'reference.npy',fc[0])
    else:
        np.testing.assert_array_equal(fc[0],np.load(r.OUT/'reference.npy'))
        pd.DataFrame(fc.T,columns=list(methods.values())).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('developmental',baseline=baseline,elapsed=r.now()-start)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert cuda.device_count()==1 and 'L40S' in cuda.get_device_name()
    model,fp=load_axis()
    ds,ids,_=setup()
    assert (old/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(old/'cell_indices.npy'))
    samples=[]
    for i in range(256,320):
        x,rc,y,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None],y[None]))
    del ds
    state.rng=torch.Generator(device='cuda')
    runner.core=core
    runner.methods=methods
    developmental(model,True)
    runner.benchmark(model,samples)
    standard(model,samples)
    developmental(model,False)
    assert r.fingerprint(model)==fp
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
