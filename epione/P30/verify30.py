"""Independent per-head eager reference, dense score grid with a sparse mask."""
import torch,math
import grad28 as g
import fused30 as f

def reference(q,k,v,b,dy,keep):
    # Build routes independently from post-RoPE pooled tensors.
    if keep==8:
        qbar=q.reshape(128,64,8,128).mean(1).transpose(0,1)
        kbar=k.reshape(128,64,128).mean(1)
        bb=b.reshape(8,128,4,128,4).mean(-1).mean(2)
        route=(torch.matmul(qbar,kbar.T).float()/math.sqrt(128)+bb).topk(8,sorted=False).indices
        assert torch.equal(route,g.routes(q,k,b,keep))
    outputs=[]
    dq=torch.empty_like(q)
    dk,dv=torch.zeros_like(k,dtype=torch.float32),torch.zeros_like(v,dtype=torch.float32)
    db=torch.empty_like(b)
    for h in range(8):
        with torch.enable_grad():
            Q,K,V,B=[x.detach().requires_grad_() for x in (q[0,:,h],k[0,:,0],v[0,:,0],b[h])]
            def logits(keys,bias):
                return 5*torch.tanh(((Q@keys.T).float()/math.sqrt(128)+bias.float())/5)
            raw=logits(K,B.repeat_interleave(16,0).repeat_interleave(16,1))
            vals=V
            if keep==8:
                active=torch.zeros(128,128,device=q.device,dtype=torch.bool).scatter_(1,route[h],True).repeat_interleave(64,0)
                gist=logits(K.reshape(128,64,128).mean(1),B.reshape(512,128,4).mean(-1).repeat_interleave(16,0))
                raw=torch.cat((raw.masked_fill(~active.repeat_interleave(64,1),-torch.inf),
                               (gist+math.log(64)).masked_fill(active,-torch.inf)),1)
                vals=torch.cat((V,V.view(128,64,192).mean(1)))
            out=torch.softmax(raw,-1).bfloat16()@vals
            outputs.append(out.detach())
            a,x,y,z=torch.autograd.grad(out,(Q,K,V,B),dy.view(1,8192,8,192)[0,:,h].bfloat16())
        dq[0,:,h]=a
        dk[0,:,0]+=x
        dv[0,:,0]+=y
        db[h]=z
        del raw,vals,out
    return (torch.stack(outputs,dim=1).reshape(1,8192,1536),dq,dk.to(k.dtype),dv.to(v.dtype),db)

class Reference(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,dtype,keep):
        ctx.save_for_backward(q,k,v,b)
        ctx.keep=keep
        return g.fused(q,k,v,b,dtype,keep)
    @staticmethod
    def backward(ctx,dy):
        with torch.autocast('cuda',enabled=False):
            return (*reference(*ctx.saved_tensors,dy,ctx.keep)[1:],None,None)

def ref_core(q,k,v,b,dtype,keep):
    return Reference.apply(q.bfloat16().contiguous(),k.bfloat16().contiguous(),v.bfloat16().contiguous(),b,dtype,keep)

def errors(x,y):
    diff=x.float()-y.float()
    return [(diff.norm()/y.float().norm().clamp_min(1e-30)).item(),diff.abs().max().item()]

def verify(keep,record):
    torch.manual_seed(0)
    args=[torch.randn(*shape,device='cuda',dtype=torch.bfloat16,requires_grad=True) for shape in
          ((1,8192,8,128),(1,8192,1,128),(1,8192,1,192),(8,512,512))]
    dy=torch.randn(1,8192,1536,device='cuda',dtype=torch.bfloat16)
    def run(fn):
        y=fn(*args,torch.bfloat16,keep)
        return (y.detach(),*torch.autograd.grad(y,args,dy))
    old=run(g.train_core)
    new=run(f.train_core)
    ref=reference(*[x.detach() for x in args],dy,keep)
    for label,vals in [('P29',old),('reference',ref)]:
        err={k:errors(x,y) for k,x,y in zip(['output','dQ','dK','dV','dBias'],new,vals)}
        record('numerical',keep=keep,against=label,errors=err)
        assert max(a for a,b in err.values())<.03 and err['output'][0]<.01
    assert torch.equal(old[0],new[0])
