"""Pilot 19. Use the Pilot 17 score and kernel for the gist variants."""
import math
import torch
import triton
import triton.language as tl
from pilot17.kernels import _scores, _att, fused


@triton.jit
def _raw(Q,K,V,B,IDS,O,LOCAL:tl.constexpr):
    # Pilot 17 two-pass softmax with only raw tokens in both passes.
    h = tl.program_id(0)
    i = tl.program_id(1)
    t = tl.arange(0,64)
    d = tl.arange(0,128)
    row = i*64+t
    q = tl.load(Q+(row[:,None]*8+h)*128+d[None,:])
    br = (h*256+row//16)*256
    denom = tl.full((64,),0.,tl.float32)
    a = tl.full((64,128),0.,tl.float32)
    c = tl.full((64,64),0.,tl.float32)
    start = tl.minimum(tl.maximum(row-256,0),3584)
    for phase in tl.static_range(2):
        for j in range(8+LOCAL):
            if LOCAL:
                block = tl.minimum(tl.maximum(i-4,0),55)+j
            else:
                block = tl.load(IDS+(h*64+i)*8+j).to(tl.int32)
            idx = block*64+t
            s = _scores(q,K,B,idx,idx//16,br)
            e = tl.exp(s-5.)
            if LOCAL:
                dist = idx[None,:]-start[:,None]
                e = tl.where((dist>=0)&(dist<512),e,0.)
            if phase==0:
                denom += tl.sum(e,axis=1)
            else:
                p = (e/denom[:,None]).to(tl.bfloat16)
                v0 = tl.load(V+idx[:,None]*192+d[None,:])
                v1 = tl.load(V+idx[:,None]*192+128+t[None,:])
                a = tl.dot(p,v0,a)
                c = tl.dot(p,v1,c)
    off = (row*8+h)*192
    tl.store(O+off[:,None]+d[None,:],a.to(tl.bfloat16))
    tl.store(O+off[:,None]+128+t[None,:],c.to(tl.bfloat16))


def verify(q,k,v,b,out,mode,ids):
    # Independent explicit reference at both ends and at tile boundaries.
    rows = torch.tensor([0,255,256,257,1023,1024,2049,3839,3840,4095],device=q.device)
    heads = torch.arange(8,device=q.device)[:,None]
    if mode=='Local':
        idx = (rows[:,None]-256).clamp(0,3584)+torch.arange(512,device=q.device)
        idx = idx.expand(8,-1,-1)
    else:
        assert ids.shape==(8,64,8) and ids.min()>=0 and ids.max()<64
        assert (ids.sort().values.diff()>0).all()
        idx = (ids[:,rows//64,:,None]*64+torch.arange(64,device=q.device)).flatten(2)
    key = k.view(-1,128)[idx]
    val = v.view(-1,192)[idx]
    bias = b[heads[:,:,None],rows[None,:,None]//16,idx//16]
    query = q[0,rows].transpose(0,1).unsqueeze(2)
    def score(key,bias):
        s = (query@key.transpose(-1,-2)).squeeze(2).float()/math.sqrt(128)
        return 5*torch.tanh((s+bias.float())/5)
    s = score(key,bias)
    if mode in ('SSA','Random'):
        omitted = torch.ones_like(b[:,:64,:64],dtype=torch.bool).scatter_(-1,ids,False)
        g = omitted.nonzero()[:,2].reshape(8,64,56)[:,rows//64]
        gb = b.reshape(8,256,64,4).mean(-1)[heads[:,:,None],rows[None,:,None]//16,g]
        gs = score(k.view(64,64,128).mean(1)[g],gb)+math.log(64)
        s = torch.cat((s,gs),-1)
        val = torch.cat((val,v.view(64,64,192).mean(1)[g]),2)
    ref = (s.softmax(-1).bfloat16().unsqueeze(2)@val).squeeze(2).float()
    actual = out.view(4096,8,192)[rows].transpose(0,1).float()
    err = ((actual-ref).norm()/ref.norm()).item()
    assert err<0.005,(mode,err)
    return err


def core(q,k,v,b,dtype,mode,layer,state):
    if mode=='Fused':
        return fused(q,k,v,b,dtype,64)
    q,k,v = [x.bfloat16().contiguous() for x in (q,k,v)]
    out = torch.empty((1,4096,1536),device=q.device,dtype=dtype)
    if mode in ('SSA','Random'):
        gk = k.reshape(64,64,128).mean(1)
        gv = v.reshape(64,64,192).mean(1)
        gb = b.reshape(8,256,64,4).mean(-1)
        if mode=='SSA':
            gq = q.reshape(64,64,8,128).mean(1).transpose(0,1)
            scores = (gq@gk.T).float()/math.sqrt(128.)+gb.reshape(8,64,4,64).mean(2)
        else:
            scores = torch.rand((8,64,64),device=q.device,generator=state.rng)
        ids = scores.topk(8,dim=-1,sorted=False).indices.contiguous()
        if mode=='SSA':
            state.routes[state.sample,layer] = ids
        mask = torch.ones_like(scores,dtype=torch.uint8,memory_format=torch.contiguous_format).scatter_(-1,ids,0)
        _att[(8,64)](q,k,v,b,ids,gk,gv,gb,mask,out,4096,8,num_warps=4,num_stages=1)
    else:
        assert mode in ('NoGist','Local')
        ids = state.routes[state.sample,layer] if mode=='NoGist' else None
        _raw[(8,64)](q,k,v,b,ids,out,int(mode=='Local'),num_warps=4,num_stages=1)
    if state.audit:
        if mode=='SSA':
            assert torch.equal(out,fused(q,k,v,b,dtype,8))
        state.errors.append(verify(q,k,v,b,out,mode,ids))
    return out
