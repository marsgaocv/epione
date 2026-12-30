"""Pilot 19. Temporary per-instance replacements, inference only."""
from contextlib import contextmanager
from types import MethodType
import numpy as np
import pandas as pd
import torch
import alphagenome_pytorch.attention as attn
from pilot11a.train import setup, LOG, r, ev
from pilot16.measure import boundaries, infer, check, cuda
from ablate import core
from types import SimpleNamespace
from diagnose_p2 import metrics

methods = {i:name for i,name in enumerate(('Fused','SSA','NoGist','Random','Local','Disabled'))}
prior = r.OUT.parent/'run-57150432'
state = SimpleNamespace(routes={},sample=0,audit=False)


def select(i):
    state.sample = i
    state.rng.manual_seed(i)


@contextmanager
def instrument(model,mark,den):
    hooks = []
    if methods[den]=='Disabled':
        for b in model.ag.tower.blocks:
            hooks.append(b['mha'].register_forward_pre_hook(lambda *_:mark('dense')))
            hooks.append(b['mha'].register_forward_hook(lambda *_:mark('other')))
    try:
        with boundaries(model,mark):
            yield
    finally:
        for hook in hooks:
            hook.remove()


def validate_labels(labels,den):
    if methods[den]=='Disabled':
        assert labels.count('dense')==labels.count('bias')==labels.count('ffn')==9
        assert labels.count('pair')==5 and 'qkv' not in labels
    else:
        check(labels)


def compact(self,x):
    return self.proj(ev.F.gelu(self.norm(x))).permute(0,3,1,2)[0].contiguous()


@contextmanager
def replace(model,den):
    mode = methods[den]
    layer = {b["mha"]:i for i,b in enumerate(model.ag.tower.blocks)}
    def mha(self,x,attention_bias,compute_dtype=None):
        B,S,_ = x.shape
        assert B == 1 and S == 4096
        if mode=='Disabled':
            return torch.zeros_like(x)
        dtype = compute_dtype or x.dtype
        h = self.norm(x.to(dtype))
        q = self.norm_q(self.q_proj(h).view(B,S,8,128))
        k = self.norm_k(self.k_proj(h).view(B,S,1,128))
        v = self.norm_v(self.v_proj(h).view(B,S,1,192))
        q = attn.apply_rope(q,inplace=True)
        k = attn.apply_rope(k,inplace=True)
        with torch.autocast('cuda',enabled=False):
            y = core(q,k,v,attention_bias,dtype,mode,layer[self],state)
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


def audit(model,sample):
    x,z = [t.cuda() for t in sample[:2]]
    state.audit = True
    for den,name in methods.items():
        state.errors = []
        select(0)
        hooks = []
        if name=='Disabled':
            before = []
            def save(m,args,y):
                assert y.count_nonzero()==0
                before.append(args[0])
            def compare(m,args):
                assert torch.equal(args[0],before[-1])
            for block in model.ag.tower.blocks:
                hooks.append(block['mha'].register_forward_hook(save))
                hooks.append(block['mlp'].register_forward_pre_hook(compare))
        with replace(model,den):
            p = infer(model,x,z)
        for hook in hooks:
            hook.remove()
        assert torch.isfinite(p).all()
        if name=='Disabled':
            assert len(before)==9
        elif name!='Fused':
            assert len(state.errors)==9
        r.record('audit',method=name,reference_errors=state.errors)
    state.audit = False
    state.routes.clear()


def benchmark(model,samples):
    events = [cuda.Event(enable_timing=True) for _ in range(256)]
    labels = []
    def mark(k):
        events[len(labels)].record()
        if k:
            labels.append(k)

    for den,name in methods.items():
        with replace(model,den):
            select(0)
            if name != "NoGist":
                state.routes.clear()
            cuda.empty_cache()
            labels.clear()
            x,z = [t.cuda() for t in samples[0][:2]]
            for _ in range(5):
                infer(model,x,z)
            select(0)
            with instrument(model,mark,den):
                p = infer(model,x,z,mark)
            validate_labels(labels,den)
            select(0)
            assert torch.isfinite(p).all() and torch.equal(p,infer(model,x,z))
            del p
            times,parts,mem = [],[],[]
            for i,(a,b,_) in enumerate(samples):
                select(i)
                x,z = a.cuda(),b.cuda()
                cuda.synchronize()
                cuda.reset_peak_memory_stats()
                events[0].record()
                p = infer(model,x,z)
                events[1].record()
                cuda.synchronize()
                times.append(events[0].elapsed_time(events[1]))
                mem.append([r.peak(),cuda.max_memory_reserved()/2**30])
                del p
            select(0)
            with instrument(model,mark,den):
                for i,(a,b,_) in enumerate(samples):
                    select(i)
                    labels.clear()
                    x,z = a.cuda(),b.cuda()
                    cuda.synchronize()
                    infer(model,x,z,mark)
                    cuda.synchronize()
                    validate_labels(labels,den)
                    parts.append([sum(events[i].elapsed_time(events[i+1])
                                      for i,l in enumerate(labels) if l==k)
                                  for k in ('dense','bias','pair')])
            np.savez(r.OUT/(name+'.npz'),ms=times,parts=parts,mem=mem)
            r.record('timing',method=name,ms=np.mean(times),sd=np.std(times),
                     parts=np.mean(parts,0).tolist(),memory=np.max(mem,0).tolist())


def validation(model,samples):
    # Accumulate squared errors over all windows after the full residual block.
    tower = model.ag.tower
    original = tower._forward_block
    layers = []
    def trace(*args,**kwargs):
        result = original(*args,**kwargs)
        layers.append(result[0])
        return result

    pred = {d:[] for d in methods}
    ss = torch.zeros(len(methods),10,device='cuda',dtype=torch.float64)
    ref_ss = torch.zeros_like(ss[0])
    tower._forward_block = trace
    try:
        for i,(a,b,_) in enumerate(samples):
            select(i)
            state.routes.clear()
            x,z = a.cuda(),b.cuda()
            for j,d in enumerate(methods):
                layers.clear()
                with replace(model,d):
                    p = infer(model,x,z)
                assert len(layers)==9 and p.shape==(1,6144,64)
                layers.append(p)
                pred[d].append(p.cpu())
                if not d:
                    ref = [t.float() for t in layers]
                    ref_ss += torch.stack([t.square().sum(dtype=torch.float64) for t in ref])
                else:
                    ss[j] += torch.stack([(t.float()-u).square().sum(dtype=torch.float64)
                                          for t,u in zip(layers,ref)])
    finally:
        del tower._forward_block
    truth = [y.cuda() for _,_,y in samples]
    for j,(d,name) in enumerate(methods.items()):
        values = metrics([p.cuda() for p in pred[d]],truth)
        r.record('validation',method=name,metrics=values,rel=(ss[j]/ref_ss).sqrt().tolist())


def developmental(model):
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
    # Reuse the matching P18 Fused developmental sufficient statistics.
    old = np.load(prior/'totals.npz')
    assert old['windows']==610
    sums[0] = torch.as_tensor(old['sums'][1])
    acc[0] = torch.as_tensor(old['acc'][1])
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        state.routes.clear()
        for m,d in enumerate(methods):
            if not d:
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
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/'totals.npz',windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    A,S = acc.cpu().numpy(),sums.cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=list(methods.values())).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert 'L40S' in cuda.get_device_name()
    ds,ids,_ = setup()
    samples = []
    for i in range(256,320):
        x,rc,y,z = ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None],y[None]))
    del ds
    model = r.frozen()
    assert len(model.ag.tower.blocks)==9
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('setup',gpu=cuda.get_device_name(),torch=torch.__version__,windows=len(samples))
    assert (prior/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(prior/'cell_indices.npy'))
    state.rng = torch.Generator(device='cuda')
    audit(model,samples[0])
    benchmark(model,samples)
    state.routes.clear()
    validation(model,samples)
    developmental(model)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
