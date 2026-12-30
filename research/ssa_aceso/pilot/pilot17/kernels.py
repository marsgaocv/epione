"""Offline attention cores for the mouse AlphaGenome MQA layout only."""
import math
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def original(q,k,v,bias,dtype):
    # Preserve eager operation order, including the BF16 autocast matmuls.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        qt,kt=q.permute(0,2,1,3),k.permute(0,2,1,3)
        att=torch.matmul(qt,kt.transpose(-2,-1)).float()
        att=att/math.sqrt(128.)
        att=att+bias.float()
        att=torch.tanh(att/5.)*5.
        weights=torch.nn.functional.softmax(att,dim=-1)
        y=torch.matmul(weights.to(dtype),v.permute(0,2,1,3)).float()
        return y.to(dtype).permute(0,2,1,3).reshape(1,q.shape[1],-1)


@triton.jit
def _scores(q,K,B,idx,b,rows):
    d=tl.arange(0,128)
    k=tl.load(K+idx[:,None]*128+d[None,:])
    s=tl.dot(q,tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    # B is supplied as a lossless tile grid. b contains the column offsets.
    bias=tl.load(B+rows[:,None]+b[None,:]).to(tl.float32)
    return 5.0*libdevice.tanh((s*0.08838834764831845+bias)*0.2)


@triton.jit
def _att(Q,K,V,B,IDS,GK,GV,GB,MASK,O,N:tl.constexpr,KEEP:tl.constexpr):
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
        for j in range(KEEP):
            if KEEP < N//64:
                block=tl.load(IDS+(h*(N//64)+i)*KEEP+j).to(tl.int32)
            else:
                block=j
            idx=block*64+t
            s=_scores(q,K,B,idx,idx//16,br)
            e=tl.exp(s-5.)
            if phase==0:
                denom+=tl.sum(e,axis=1)
            else:
                p=(e/denom[:,None]).to(tl.bfloat16)
                v0=tl.load(V+idx[:,None]*192+d[None,:])
                v1=tl.load(V+idx[:,None]*192+128+t[None,:])
                a=tl.dot(p,v0,a)
                c=tl.dot(p,v1,c)
        if KEEP < N//64:
            for j in range(tl.cdiv(N//64,64)):
                g=j*64+t
                idx=g%(N//64)
                valid=tl.load(MASK+(h*(N//64)+i)*(N//64)+idx)
                gr=(h*(N//16)+row//16)*(N//64)
                s=_scores(q,GK,GB,idx,idx,gr)
                e=tl.where((g[None,:]<N//64)&(valid[None,:]!=0),64.*tl.exp(s-5.),0.)
                if phase==0:
                    denom+=tl.sum(e,axis=1)
                else:
                    p=(e/denom[:,None]).to(tl.bfloat16)
                    v0=tl.load(GV+idx[:,None]*192+d[None,:])
                    v1=tl.load(GV+idx[:,None]*192+128+t[None,:])
                    a=tl.dot(p,v0,a)
                    c=tl.dot(p,v1,c)
    off=(row*8+h)*192
    tl.store(O+off[:,None]+d[None,:],a.to(tl.bfloat16))
    tl.store(O+off[:,None]+128+t[None,:],c.to(tl.bfloat16))


def fused(q,k,v,b,dtype,keep):
    n=q.shape[1]
    chunks=n//64
    assert b.shape==(8,n//16,n//16) and b.is_contiguous()
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    if keep<chunks:
        # Pool post-RoPE keys and queries. Rank by mean query/key and bias
        # per chunk. Softcap is monotone so it does not affect this ranking.
        gk=k.reshape(chunks,64,128).mean(1)
        gv=v.reshape(chunks,64,192).mean(1)
        gq=q.reshape(chunks,64,8,128).mean(1).transpose(0,1)
        gb=b.reshape(8,n//16,chunks,4).mean(-1)
        scores=(gq@gk.T).float()/math.sqrt(128.)+gb.reshape(8,chunks,4,chunks).mean(2)
        ids=scores.topk(keep,dim=-1,sorted=False).indices.contiguous()
        mask=torch.ones_like(scores,dtype=torch.uint8,memory_format=torch.contiguous_format).scatter_(-1,ids,0)
    else:
        ids=gk=gv=gb=mask=None
    out=torch.empty((1,n,1536),device=q.device,dtype=dtype)
    _att[(8,chunks)](q,k,v,b,ids,gk,gv,gb,mask,out,n,keep,num_warps=4,num_stages=1)
    return out
