"""Fixed genomic test protocol. No fitting or method selection."""
from pathlib import Path
import sys
import hashlib
import json
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
from pilot24.run24 import load_axis,runner,core,r,ev,select,state,cuda,infer,metrics
import data

methods={-1:'Original',0:'Fused',72:'LocalGist_8',136:'SSA_8'}
old=r.OUT.parent/'run-57203800'
patched=runner.replace
def replace(model,d):
    return nullcontext() if d==-1 else patched(model,d)


def panels():
    plan=Path(__file__).with_name('protocol.md').read_bytes()
    sha=hashlib.sha256(plan).hexdigest()
    assert sha=='d69011cab142f688b4ffc22a7e7c0152b1b02c7c4e4374aadc76927d7972cd4e'
    (r.OUT/'protocol.md').write_bytes(plan)
    assert hashlib.sha256(data.BED.read_bytes()).hexdigest()==data.SHA
    cols=['chrom','start','end','fold']
    bed=pd.read_csv(data.BED,sep='\t',names=cols)
    wins=bed[bed.fold=='fold3'].reset_index(drop=True)
    pd.testing.assert_frame_equal(wins,pd.read_csv(data.R/'merfish_eval/fold3_windows.tsv',sep='\t'))
    assert len(wins)==1473 and ((wins.end-wins.start)==196608).all()
    ordered=bed.sort_values(['chrom','start'])
    assert (ordered.groupby('chrom').start.diff().dropna()>=196608).all()
    past=pd.read_csv(old/'windows.tsv',sep='\t')
    assert not len(past.merge(wins,on=cols[:3]))
    test=wins.sample(n=64,random_state=0).reset_index(drop=True)
    test.to_csv(r.OUT/'windows.tsv',sep='\t',index=False)
    f=data.R/'merfish_frag'
    keys=['celltype','fold','chrom','start','end','peak_idx','logFC','logCPM','FDR']
    pieces=[]
    for part in pd.read_csv(f/'within_type_valset.tsv.gz',sep='\t',chunksize=100000):
        v=part[(part.fold=='fold3')&part.celltype.isin(ev.TYPES)]
        yes=(v.FDR<.05)&(v.logFC.abs()>=np.log2(1.5))
        assert np.array_equal(yes,v.reproducible)
        pieces.append(v.loc[yes,keys])
    v=pd.concat(pieces,ignore_index=True)
    peaks=pd.concat([g.sample(n=min(len(g),200),random_state=0) for _,g in v.groupby('celltype')],ignore_index=True)
    archive=pd.read_csv(f/'within_type_eval_axesw_s4000.tsv',sep='\t',usecols=keys)
    expected=archive.loc[archive.fold=='fold3',keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(peaks,expected,atol=1e-10,rtol=1e-10)
    assert len(peaks)==1229 and not peaks.duplicated(['celltype','peak_idx']).any()
    assert set(peaks.celltype)==set(ev.TYPES) and set(peaks.fold)=={'fold3'}
    by={c:g.sort_values('start') for c,g in wins.groupby('chrom')}
    peaks['wi']=[by[c].index[by[c].start.searchsorted(a,side='right')-1] for c,a in zip(peaks.chrom,peaks.start)]
    target=wins.loc[peaks.wi].reset_index(drop=True)
    assert ((target.chrom==peaks.chrom)&(target.start<=peaks.start)&(peaks.start<peaks.end)&(peaks.end<=target.end)).all()
    peaks.to_csv(r.OUT/'panel.tsv',sep='\t',index=False)
    wins.to_csv(r.OUT/'test_windows.tsv',sep='\t',index=False)
    r.record('panels',sha256=sha,windows=len(wins),atac=len(test),developmental=int(peaks.wi.nunique()),
             records=len(peaks),distinct=int(peaks.peak_idx.nunique()),counts=peaks.celltype.value_counts().to_dict())
    return test,wins,peaks


class TestDataset(data.sb.ScoobyATACDataset):
    def _get_rng(self,i):
        return super()._get_rng(256+i)


def samples_for(frame):
    emb = pd.read_parquet(data.R/'scgpt/stage1_ft160k_mixed/embedding.parquet')
    cells = pd.read_csv(data.R/'rna/cells.tsv.gz',sep='\t',index_col=0)
    cells = cells.loc[[c for c in emb.obs_names if c in cells.index]].sort_values('sample',kind='stable')
    states = np.vstack(emb.set_index('obs_names').loc[cells.index,'embedding'].values).astype('float32')
    assert states.shape==(43123,512)
    ds = TestDataset(data.MouseReader(cells),data.ROOT/'genome/mm10/mm10.fa',frame,states,
        neighbors=data.sp.csr_matrix((len(cells),len(cells)),dtype=np.float32),
        cell_sample_size=64,seed=0,shift_aug=0,rc_aug=False)
    ids=np.load(old/'cell_indices.npy')[256:320]
    np.save(r.OUT/'cell_indices.npy',ids)
    samples=[]
    for i in range(64):
        x,rc,y,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None],y[None]))
    return samples


def standard(model,samples):
    truth=[y.cuda() for _,_,y in samples]
    arrays={'target':torch.cat(truth).cpu().numpy()}
    for d,name in methods.items():
        with replace(model,d):
            preds=[infer(model,x.cuda(),z.cuda()) for x,z,_ in samples]
        arrays[name]=torch.cat(preds).cpu().numpy()
        assert arrays[name].shape==(64,6144,64) and np.isfinite(arrays[name]).all()
        arrays[name+'_loss']=torch.stack([r.loss(a,b) for a,b in zip(preds,truth)]).cpu().numpy()
        r.record('test',method=name,metrics=metrics(preds,truth))
    np.savez(r.OUT/'standard.npz',**arrays)


def developmental(model,wins,peaks):
    total=peaks.wi.nunique()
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
    output='totals.npz'
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        state.routes.clear()
        for m,d in enumerate(methods):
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
        if j in (0,4) or (j+1)%50==0 or j+1==total:
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/output,windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    limit=len(methods)
    A,S = acc[:limit].cpu().numpy(),sums[:limit].cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=list(methods.values())).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('developmental',elapsed=r.now()-start)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert cuda.device_count()==1 and 'L40S' in cuda.get_device_name()
    test,wins,peaks=panels()
    model,fp=load_axis()
    assert fp==json.loads((old/'metrics.jsonl').read_text().splitlines()[0])['fingerprint']
    samples=samples_for(test)
    state.rng=torch.Generator(device='cuda')
    runner.core=core
    runner.methods=methods
    runner.replace=replace
    runner.benchmark(model,samples)
    standard(model,samples)
    developmental(model,wins,peaks)
    assert r.fingerprint(model)==fp
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
