"""Pilot 17 fused attention with an inclusive direct-distance mask."""
import torch
import triton
import triton.language as tl
from pilot17.kernels import _scores

@triton.jit
def _masked(Q,K,V,B,O,N:tl.constexpr,R:tl.constexpr):
    # One 64-query block per head. Recompute logits in pass two so the
    # tensor-core AV product uses normalized BF16 probabilities as in ACESO.
    h=tl.program_id(0)
    i=tl.program_id(1)
    t=tl.arange(0,64)
    d=tl.arange(0,128)
    row=i*64+t
    q=tl.load(Q+(row[:,None]*8+h)*128+d[None,:])
    br=(h*(N//16)+row//16)*(N//16)
    denom=tl.full((64,),0.,tl.float32)
    a=tl.full((64,128),0.,tl.float32)
    c=tl.full((64,64),0.,tl.float32)
    # All logits are bounded by 5. A common shift of 5 is safe for FP32.
    for phase in tl.static_range(2):
        for block in range(N//64):
            idx=block*64+t
            s=_scores(q,K,B,idx,idx//16,br)
            e=tl.where(tl.abs(row[:,None]-idx[None,:])<=R,tl.exp(s-5.),0.)
            if phase==0:
                denom+=tl.sum(e,axis=1)
            else:
                p=(e/denom[:,None]).to(tl.bfloat16)
                v0=tl.load(V+idx[:,None]*192+d[None,:])
                v1=tl.load(V+idx[:,None]*192+128+t[None,:])
                a=tl.dot(p,v0,a)
                c=tl.dot(p,v1,c)
    off=(row*8+h)*192
    tl.store(O+off[:,None]+d[None,:],a.to(tl.bfloat16))
    tl.store(O+off[:,None]+128+t[None,:],c.to(tl.bfloat16))


def masked(q,k,v,b,dtype,kb,check):
    n=q.shape[1]
    radius=kb*1000//128
    assert n==4096 and b.shape==(8,256,256) and b.is_contiguous()
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    out=torch.empty((1,n,1536),device=q.device,dtype=dtype)
    _masked[(8,64)](q,k,v,b,out,n,radius,num_warps=4,num_stages=1)
    if check is not None:
        # Explicit reference over real queries, including edge and cutoff cases.
        row=torch.tensor([0,1,radius-1,radius,2048,n-radius-1,n-1],device=q.device)
        col=torch.arange(n,device=q.device)
        allowed=(row[:,None]-col).abs()*128<=kb*1000
        assert allowed[0].sum()==radius+1
        scores=(q[0,row].transpose(0,1)@k.view(n,128).T).float()/(128**.5)
        scores+=b[:,row[:,None]//16,col//16].float()
        logits=(5*torch.tanh(scores/5)).masked_fill(~allowed,-torch.inf)
        ref=(logits.softmax(-1).bfloat16()@v.view(n,192)).float()
        actual=out.view(n,8,192)[row].transpose(0,1).float()
        err=((actual-ref).norm()/ref.norm()).item()
        assert err<0.005,(kb,err)
        check.append(err)
    return out
