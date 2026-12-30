"""Validation-only offline replay. No attention replacement inside the model."""
import math
import torch
import triton
import numpy as np
from torch.nn import functional as F
from alphagenome_pytorch.attention import apply_rope
from pilot11a.train import setup,LOG,r
from kernels import original,fused

cuda=torch.cuda
levels=(16,8,4,2)
# BF16 numerical agreement criterion, per window and layer.
REL_TOL=0.01
COS_MIN=0.9999


def measure(fn,reps):
    for _ in range(3):
        fn()
    cuda.synchronize()
    start=cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    ticks=[cuda.Event(enable_timing=True) for _ in range(reps+1)]
    ticks[0].record()
    for i in range(reps):
        y=fn()
        ticks[i+1].record()
        if i<reps-1:
            del y
    cuda.synchronize()
    peak=cuda.max_memory_allocated()-start
    times=[s.elapsed_time(t) for s,t in zip(ticks,ticks[1:])]
    return y,dict(ms=sum(times)/reps,median=float(np.median(times)),peak_mib=peak/2**20,reps=reps)


def error(x,y):
    a,b=x.double().flatten(),y.double().flatten()
    delta=(a-b)
    rel=(delta.norm()/b.norm()).item()
    cos=(torch.dot(a,b)/(a.norm()*b.norm())).item()
    return dict(rel=rel,cos=cos,max_abs=delta.abs().max().item())


def capture(model,x):
    # The installed norm_q/k outputs are rotated in place. Retain references
    # through both RoPE calls and compare against the true projection input.
    hooks=[]
    data=[]
    def grab(dst,key,inp=False):
        def hook(m,args,res):
            dst[key]=args[0] if inp else res
        return hook
    for block in model.ag.tower.blocks:
        m=block['mha']
        d={}
        data.append(d)
        for layer,key,inp in [(m.norm_q,'q',False),(m.norm_k,'k',False),(m.norm_v,'v',False),
                              (m.linear_embedding,'ref',True),(block['attn_bias'],'pair',True),
                              (block['attn_bias'],'bias',False)]:
            hooks.append(layer.register_forward_hook(grab(d,key,inp)))
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            model.forward_seq_to_emb(x)
    finally:
        for hook in hooks:
            hook.remove()
    return data


def run_case(mod,d,dtype,kind,window,layer,reps):
    q,k,v,pair=[d[s] for s in ('q','k','v','pair')]
    n=q.size(1)
    def expanded():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return mod(pair)
    def compact():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return mod.proj(F.gelu(mod.norm(pair))).permute(0,3,1,2)[0].contiguous()
    b,bc=measure(compact,reps)
    full,bf=measure(expanded,reps)
    if 'bias' in d:
        assert torch.equal(full,d['bias'])
    assert torch.equal(full.view(1,8,n//16,16,n//16,16),
                       b[None,:,:,None,:,None].expand(1,8,n//16,16,n//16,16))
    for x,stats in [(full,bf),(b,bc)]:
        stats['storage_mib']=x.numel()*x.element_size()/2**20
    if window==0 and layer in (1,5):
        r.record('shape',n=n,kind=kind,layer=layer,shapes={s:list(d[s].shape) for s in ['q','k','v']},
                 dtypes=list(map(str,[q.dtype,k.dtype,v.dtype,b.dtype,dtype])))
    ref,orig=measure(lambda:original(q,k,v,full,dtype),reps)
    if 'ref' in d:
        assert torch.equal(ref,d['ref']),error(ref,d['ref'])
    del full
    result={'original':dict(**orig,rel=0.,cos=1.,max_abs=0.)}
    # Rotate variant order to distribute clock and temperature effects.
    for den in np.roll([1,*levels],(window+layer)%5).tolist():
        out,stats=measure(lambda:fused(q,k,v,b,dtype,n//64//den),reps)
        stats.update(error(out,ref))
        assert math.isfinite(stats['rel']) and math.isfinite(stats['cos'])
        if den==1:
            stats['passed']=stats['rel']<=REL_TOL and stats['cos']>=COS_MIN
        result['fused' if den==1 else f'ssa{den}']=stats
        del out
    r.record('case',kind=kind,n=n,layer=layer,window=window,expanded=bf,compact=bc,methods=result)


def synthetic(n,block):
    # Shape scaling only: random normalized projections with actual rotary
    # transform, and synthetic coarse pair activations through the bias module.
    m=block['mha']
    def rnd(*shape):
        return torch.randn((1,n,*shape),device='cuda',dtype=torch.bfloat16)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return dict(q=apply_rope(m.norm_q(rnd(8,128)),inplace=True),
                    k=apply_rope(m.norm_k(rnd(1,128)),inplace=True),
                    v=m.norm_v(rnd(1,192)),pair=torch.randn(1,n//16,n//16,128,device='cuda'))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    ds,ids,_=setup()
    model=r.frozen()
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    dtype=model.ag.dtype_policy.compute_dtype
    blocks=model.ag.tower.blocks
    assert len(blocks)==9 and 'L40S' in cuda.get_device_name()
    r.record('setup',gpu=cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
             rel_tol=REL_TOL,cos_min=COS_MIN)
    for i in range(256,320):
        x,rc,_,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        data=capture(model,x.T[None].cuda())
        for j,block in enumerate(blocks):
            run_case(block['attn_bias'],data[j],dtype,'real',i-256,j+1,32)
        del data
    r.record('real_done',cases=576)
    del ds
    for n in [1024,2048,4096,8192,16384]:
        cuda.empty_cache()
        for i in range(3):
            try:
                run_case(blocks[4]['attn_bias'],synthetic(n,blocks[4]),dtype,'synthetic',i,5,12)
            except torch.cuda.OutOfMemoryError:
                r.record('oom',n=n,window=i)
                break
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('done',unchanged=True)


if __name__=='__main__':
    main()
