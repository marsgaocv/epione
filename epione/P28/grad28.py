"""P28 autograd bridge for the unchanged P17/P26 Triton forward."""
import torch, math
from pilot17.kernels import fused

def routes(q,k,b,keep):
    c=q.shape[1]//64
    if c==keep:return None
    gq=q.reshape(c,64,8,128).mean(1).transpose(0,1)
    gk=k.reshape(c,64,128).mean(1)
    gb=b.reshape(8,c*4,c,4).mean(-1)
    return ((gq@gk.T).float()/math.sqrt(128.)+gb.reshape(8,c,4,c).mean(2)).topk(keep,dim=-1,sorted=False).indices

def cap(x,b):
    return 5*torch.tanh((x.float()/math.sqrt(128.)+b.float())/5)

def head(q,k,v,b,ids):
    n=q.size(0)
    c=n//64
    if ids is None:
        logits=cap(q@k.T,b.repeat_interleave(16,0).repeat_interleave(16,1))
        return logits.softmax(-1).bfloat16()@v
    # Fixed discrete routes. Differentiate selected tokens and all unselected means.
    idx=ids.flatten()
    def pick(t):
        return t.reshape(c,64,-1).index_select(0,idx).reshape(c,-1,t.shape[-1])
    qr=q.view(c,64,128)
    grid=b.reshape(c,4,c,4)
    bias=grid.gather(2,ids[:,None,:,None].expand(-1,4,-1,4)).flatten(2)
    raw=cap(qr@pick(k).transpose(1,2),bias.repeat_interleave(16,1).repeat_interleave(16,2))
    gist=cap(q@k.view(c,64,128).mean(1).T,grid.mean(3).reshape(-1,c).repeat_interleave(16,0)).view(c,64,c)
    mask=torch.zeros(c,c,device=q.device,dtype=torch.bool).scatter_(1,ids,True)
    logits=torch.cat([raw,(gist+math.log(64)).masked_fill(mask[:,None],-torch.inf)],2)
    values=torch.cat([pick(v),v.view(c,64,192).mean(1).expand(c,-1,-1)],1)
    return (logits.softmax(-1).bfloat16()@values).reshape(n,192)

class Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,dtype,keep):
        ctx.save_for_backward(q,k,v,b)
        ctx.keep=keep
        return fused(q,k,v,b,dtype,keep)
    @staticmethod
    def backward(ctx,dy):
        with torch.autocast('cuda',enabled=False):
            q,k,v,b=ctx.saved_tensors
            ids=routes(q,k,b,ctx.keep)
            dq=torch.empty_like(q)
            dk=torch.zeros_like(k,dtype=torch.float32)
            dv=torch.zeros_like(v,dtype=torch.float32)
            db=torch.empty_like(b)
            dy=dy.reshape(1,-1,8,192)
            for h in range(8):
                with torch.enable_grad():
                    args=[x.detach().requires_grad_() for x in (q[0,:,h],k[0,:,0],v[0,:,0],b[h])]
                    out=head(*args,None if ids is None else ids[h])
                    a,x,y,z=torch.autograd.grad(out,args,dy[0,:,h].bfloat16())
                dq[0,:,h]=a
                dk[0,:,0]+=x
                dv[0,:,0]+=y
                db[h]=z
            return dq,dk.to(k.dtype),dv.to(v.dtype),db,None,None

def train_core(q,k,v,b,dtype,keep):
    if not torch.is_grad_enabled():return fused(q,k,v,b,dtype,keep)
    return Core.apply(q.bfloat16().contiguous(),k.bfloat16().contiguous(),v.bfloat16().contiguous(),b,dtype,keep)

def verify_core(record):
    # Independent masked full-grid reference on 16 blocks; no gathering.
    n=1024;c=16
    for keep in [16,8]:
        q,k,v,b=[torch.randn(*shape,device='cuda',dtype=torch.bfloat16).requires_grad_() for shape in [(1,n,8,128),(1,n,1,128),(1,n,1,192),(8,64,64)]]
        out=train_core(q,k,v,b,torch.bfloat16,keep)
        dy=torch.randn_like(out)
        grad=torch.autograd.grad(out,(q,k,v,b),dy)
        ids=routes(q.detach(),k.detach(),b.detach(),keep)
        query=q[0].transpose(0,1)
        key=k[0,:,0]
        val=v[0,:,0]
        bias=b.repeat_interleave(16,1).repeat_interleave(16,2)
        logits=cap(query@key.T,bias)
        if ids is not None:
            active=torch.zeros(8,c,c,device='cuda',dtype=torch.bool).scatter_(2,ids,True).repeat_interleave(64,1)
            raw=logits.masked_fill(~active.repeat_interleave(64,2),-torch.inf)
            gist=cap(query@key.reshape(c,64,-1).mean(1).T,bias.reshape(8,n,c,64).mean(-1))
            logits=torch.cat([raw,(gist+math.log(64)).masked_fill(active,-torch.inf)],-1)
            val=torch.cat([val,val.reshape(c,64,-1).mean(1)])
        ref=(logits.softmax(-1).bfloat16()@val).transpose(0,1).reshape_as(out)
        other=torch.autograd.grad(ref,(q,k,v,b),dy)
        errors=[float((x.float()-y.float()).norm()/y.float().norm()) for x,y in zip((out,*grad),(ref,*other))]
        record('reference',keep=keep,relative_l2_forward_q_k_v_bias=errors)
        assert errors[0]<.01 and max(errors[1:])<.03

