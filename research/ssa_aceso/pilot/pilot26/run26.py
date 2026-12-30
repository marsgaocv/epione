"""Pilot 26. Native 524 kb and 1 Mb, fixed P24 fold-4 panels."""
from contextlib import contextmanager
from types import MethodType
import json
import numpy as np
import pandas as pd
import torch
import alphagenome_pytorch.attention as attn
from epione.models.aceso._alphagenome import _crop_bounds
from pilot24.run24 import load_axis, runner, r, ev, select, state, cuda, infer, metrics, setup
from pilot17.kernels import fused, _att
from run19 import compact

# (context index, number of raw blocks, family)
methods={(0,64,'dense'):'F524', (0,8,'ssa'):'S524',
         (1,128,'original'):'O1', (1,128,'dense'):'F1',
         (1,16,'local'):'G1', (1,16,'ssa'):'S1', (1,8,'ssa'):'S6'}
old=r.OUT.parent/'run-57203800'


def core(q,k,v,b,dtype,mode):
    length,keep,family=mode
    n=q.shape[1]
    chunks=n//64
    assert n==4096<<length and b.shape==(8,n//16,n//16)
    if family!='local':
        return fused(q,k,v,b,dtype,keep)
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    out=torch.empty((1,n,1536),device=q.device,dtype=dtype)
    gk=k.reshape(chunks,64,128).mean(1)
    gv=v.reshape(chunks,64,192).mean(1)
    gb=b.reshape(8,n//16,chunks,4).mean(-1)
    starts=(torch.arange(chunks,device=q.device)-keep//2).clamp(0,chunks-keep)
    ids=(starts[:,None]+torch.arange(keep,device=q.device)).expand(8,-1,-1).contiguous()
    mask=torch.ones((8,chunks,chunks),device=q.device,dtype=torch.uint8).scatter_(-1,ids,0)
    _att[(8,chunks)](q,k,v,b,ids,gk,gv,gb,mask,out,n,keep,num_warps=4,num_stages=1)
    return out


@contextmanager
def replace(model,den):
    if den[2]=='original':
        yield
        return
    def mha(self,x,attention_bias,compute_dtype=None):
        B,S,_ = x.shape
        assert B==1 and S==(4096<<den[0])
        dtype = compute_dtype or x.dtype
        h = self.norm(x.to(dtype))
        q = self.norm_q(self.q_proj(h).view(B,S,8,128))
        k = self.norm_k(self.k_proj(h).view(B,S,1,128))
        v = self.norm_v(self.v_proj(h).view(B,S,1,192))
        q = attn.apply_rope(q,inplace=True)
        k = attn.apply_rope(k,inplace=True)
        with torch.autocast('cuda',enabled=False):
            y = core(q,k,v,attention_bias,dtype,den)
        return self.final_norm(self.linear_embedding(y))

    patched = []
    try:
        for block in model.ag.tower.blocks:
            for key,fn in [('attn_bias',compact),('mha',mha)]:
                mod = block[key]
                assert 'forward' not in vars(mod)
                mod.forward = MethodType(fn,mod)
                patched.append(mod)
        yield
    finally:
        for mod in patched:
            del mod.forward



def extend(fa,w,x):
    assert w.end-w.start==196608 and w.fold=='fold4' and ev.FLANK==163840
    y=ev._window_onehot(fa,w.chrom,int(w.start),int(w.end),425984)
    assert y.shape==(1048576,4) and np.array_equal(y[262144:-262144],x)
    return y


def verify(model,samples):
    assert attn._MAX_RELATIVE_DISTANCE==8192
    for d,name in methods.items():
        l=d[0]
        x,z,_=samples[l][0]
        L=524288<<l
        assert x.shape==(1,4,L)
        for res in (1,2,4,8,16,32,64,128):
            lo,hi=_crop_bounds(L,res)
            assert lo*res+8192==(L-196608)//2 and hi*res-8192==(L+196608)//2
        n=L//128
        shapes=[]
        hooks=[block['attn_bias'].register_forward_hook(lambda m,args,y: shapes.append(tuple(y.shape)))
               for block in model.ag.tower.blocks]
        with replace(model,d):
            pred=infer(model,x.cuda(),z.cuda())
        for hook in hooks:
            hook.remove()
        assert shapes==[(1,8,n,n) if name=='O1' else (8,n//16,n//16)]*9
        assert pred.shape==(1,6144,64) and pred.isfinite().all()
        r.record('compatible',method=name,tokens=n,bias=shapes[0],bins=6144)
    del pred
    cuda.empty_cache()


def standard(model,samples):
    truth=[y.cuda() for _,_,y in samples[0]]
    arrays={'target':torch.cat(truth).cpu().numpy()}
    for d,name in methods.items():
        with replace(model,d):
            preds=[infer(model,x.cuda(),z.cuda()) for x,z,_ in samples[d[0]]]
        arrays[name]=torch.cat(preds).cpu().numpy()
        assert arrays[name].shape==(64,6144,64) and np.isfinite(arrays[name]).all()
        arrays[name+'_loss']=torch.stack([r.loss(a,b) for a,b in zip(preds,truth)]).cpu().numpy()
        r.record('validation',method=name,metrics=metrics(preds,truth))
    np.savez(r.OUT/'standard.npz',**arrays)


def developmental(model):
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
    output='totals.npz'
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        inputs=(x,extend(fa,window,x))
        state.routes.clear()
        for m,d in enumerate(methods):
            x=inputs[d[0]]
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
    model,fp=load_axis()
    ds,ids,_=setup()
    assert (old/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(old/'cell_indices.npy'))
    assert fp==json.loads((old/'metrics.jsonl').read_text().splitlines()[0])['fingerprint']
    fa=ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    samples=[[],[]]
    for i in range(256,320):
        x,rc,y,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        longer=torch.from_numpy(extend(fa,ds.intervals.iloc[i],x.numpy()))
        for group,t in zip(samples,(x,longer)):
            group.append((t.T[None],z[None],y[None]))
    fa.close()
    del ds
    state.rng=torch.Generator(device='cuda')
    verify(model,samples)
    runner.replace=replace
    for l in range(2):
        runner.methods={d:name for d,name in methods.items() if d[0]==l}
        runner.benchmark(model,samples[l])
    standard(model,samples)
    developmental(model)
    assert r.fingerprint(model)==fp
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
