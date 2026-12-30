"""Fixed 8192-token, eight-head P28 backward. No eager gradient path."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import grad28 as g
from contextlib import nullcontext
from collections import Counter

calls=Counter()
region=lambda k:nullcontext()

@triton.jit
def _inverse(M,INV,COUNT):
    # Construct the exact transpose of the raw route graph without padding work.
    h=tl.program_id(0)
    j=tl.program_id(1)
    i=tl.arange(0,128)
    active=(tl.load(M+(h*128+i)*128+j)==0).to(tl.int32)
    rank=tl.cumsum(active,axis=0)-1
    tl.store(INV+(h*128+j)*128+rank,i,mask=active!=0)
    tl.store(COUNT+h*128+j,tl.sum(active,axis=0))

@triton.jit
def _tile(q,dy0,dy1,k,v0,v1,b,valid,G:tl.constexpr):
    z=tl.dot(q,tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    t=libdevice.tanh((z*0.08838834764831845+b.to(tl.float32))*0.2)
    e=tl.exp(5.*t-5.)
    if G:
        e=tl.where(valid[None,:]!=0,e*64.,0.)
    dp=tl.dot(dy0,tl.trans(v0))
    dp=tl.dot(dy1,tl.trans(v1),dp).to(tl.bfloat16).to(tl.float32)
    return e,t,dp

@triton.jit
def _row(Q,K,V,B,DO,IDS,GK,GV,GB,M,ST,DQ,DB,DGB,
         KEEP:tl.constexpr,DERIV:tl.constexpr):
    # First pass computes Z and sum(P*dP), retaining the BF16 dP rounding.
    # Second pass computes dQ and reduces bias within 16x16 tiles.
    h=tl.program_id(0)
    i=tl.program_id(1)
    x=tl.arange(0,64)
    d=tl.arange(0,128)
    r=i*64+x
    u=r*8+h
    q=tl.load(Q+u[:,None]*128+d[None,:])
    dy0=tl.load(DO+u[:,None]*192+d[None,:])
    dy1=tl.load(DO+u[:,None]*192+128+x[None,:])
    if DERIV:
        inv=tl.load(ST+h*8192+r)
        delta=tl.load(ST+65536+h*8192+r)
        dq=tl.full((64,128),0.,tl.float32)
    else:
        den=tl.full((64,),0.,tl.float32)
        num=tl.full((64,),0.,tl.float32)
    for kind in tl.static_range(2 if KEEP<128 else 1):
        for j in range(KEEP if kind==0 else 2):
            if kind==0:
                if KEEP<128:
                    block=tl.load(IDS+(h*128+i)*KEEP+j).to(tl.int32)
                else:
                    block=j
                cols=block*64+x
                k=tl.load(K+cols[:,None]*128+d[None,:])
                v0=tl.load(V+cols[:,None]*192+d[None,:])
                v1=tl.load(V+cols[:,None]*192+128+x[None,:])
                b=tl.load(B+(h*512+r[:,None]//16)*512+cols[None,:]//16)
                ok=tl.full((64,),1,tl.int32)
            else:
                cols=j*64+x
                k=tl.load(GK+cols[:,None]*128+d[None,:])
                v0=tl.load(GV+cols[:,None]*192+d[None,:])
                v1=tl.load(GV+cols[:,None]*192+128+x[None,:])
                b=tl.load(GB+(h*512+r[:,None]//16)*128+cols[None,:])
                ok=tl.load(M+(h*128+i)*128+cols).to(tl.int32)
            e,t,dp=_tile(q,dy0,dy1,k,v0,v1,b,ok,kind==1)
            if DERIV:
                ds=e*inv[:,None]*(dp-delta[:,None])*(1.-t*t)
                dl=(ds*0.08838834764831845).to(tl.bfloat16)
                dq=tl.dot(dl,k,dq)
                a=tl.arange(0,4)
                if kind==0:
                    # Bias is BF16 before expansion in the official model.
                    db0=tl.sum(tl.reshape(ds.to(tl.bfloat16).to(tl.float32),(64,4,16)),axis=2)
                    db=tl.sum(tl.reshape(db0.to(tl.bfloat16).to(tl.float32),(4,16,4)),axis=1)
                    tl.store(DB+((h*512+i*4+a[:,None])*512+block*4+a[None,:]),db)
                else:
                    dg=tl.sum(tl.reshape(ds.to(tl.bfloat16).to(tl.float32),(4,16,64)),axis=1)
                    tl.store(DGB+(h*512+i*4+a[:,None])*128+cols[None,:],dg)
            else:
                den+=tl.sum(e,axis=1)
                num+=tl.sum(e*dp,axis=1)
    if DERIV:
        tl.store(DQ+u[:,None]*128+d[None,:],dq)
    else:
        tl.store(ST+h*8192+r,1./den)
        tl.store(ST+65536+h*8192+r,num/den)

@triton.jit
def _col(Q,K,V,B,DO,M,INV,COUNT,ST,DK,DV,SPARSE:tl.constexpr,G:tl.constexpr):
    # One owner per (head, key tile). Raw sparse columns visit only actual
    # incoming query blocks. Gist columns traverse the complement with a mask.
    h=tl.program_id(0)
    j=tl.program_id(1)
    a=tl.arange(0,32)
    x=tl.arange(0,64)
    d=tl.arange(0,128)
    cols=j*32+a
    k=tl.load(K+cols[:,None]*128+d[None,:])
    v0=tl.load(V+cols[:,None]*192+d[None,:])
    v1=tl.load(V+cols[:,None]*192+128+x[None,:])
    dk=tl.full((32,128),0.,tl.float32)
    dv0=tl.full((32,128),0.,tl.float32)
    dv1=tl.full((32,64),0.,tl.float32)
    if SPARSE and not G:
        length=tl.load(COUNT+h*128+j//2)
    else:
        length=128
    for l in range(length):
        if SPARSE and not G:
            i=tl.load(INV+(h*128+j//2)*128+l)
        else:
            i=l
        r=i*64+x
        u=r*8+h
        q=tl.load(Q+u[:,None]*128+d[None,:])
        dy0=tl.load(DO+u[:,None]*192+d[None,:])
        dy1=tl.load(DO+u[:,None]*192+128+x[None,:])
        if G:
            b=tl.load(B+(h*512+r[:,None]//16)*128+cols[None,:])
            ok=tl.load(M+(h*128+i)*128+cols).to(tl.int32)
        else:
            b=tl.load(B+(h*512+r[:,None]//16)*512+cols[None,:]//16)
            ok=tl.full((32,),1,tl.int32)
        e,t,dp=_tile(q,dy0,dy1,k,v0,v1,b,ok,G)
        inv=tl.load(ST+h*8192+r)
        delta=tl.load(ST+65536+h*8192+r)
        p=e*inv[:,None]
        ds=p*(dp-delta[:,None])*(1.-t*t)
        dl=(ds*0.08838834764831845).to(tl.bfloat16)
        dk=tl.dot(tl.trans(dl),q,dk)
        prob=tl.trans(p.to(tl.bfloat16))
        dv0=tl.dot(prob,dy0,dv0)
        dv1=tl.dot(prob,dy1,dv1)
    off=h*(128 if G else 8192)+cols
    tl.store(DK+off[:,None]*128+d[None,:],dk)
    tl.store(DV+off[:,None]*192+d[None,:],dv0)
    tl.store(DV+off[:,None]*192+128+x[None,:],dv1)

@triton.jit
def _reduce(R,GIST,O,D:tl.constexpr,SPARSE:tl.constexpr):
    idx=tl.program_id(0)*512+tl.arange(0,512)
    acc=tl.full((512,),0.,tl.float32)
    for h in tl.static_range(8):
        x=tl.load(R+h*8192*D+idx).to(tl.float32)
        if SPARSE:
            g=tl.load(GIST+h*128*D+idx//(64*D)*D+idx%D)
            x=(x+g.to(tl.float32)*(1./64.)).to(tl.bfloat16).to(tl.float32)
        acc+=x
    tl.store(O+idx,acc)

@triton.jit
def _bias(DB,DGB):
    idx=tl.program_id(0)*512+tl.arange(0,512)
    tl.store(DB+idx,tl.load(DB+idx).to(tl.float32)+tl.load(DGB+idx//4).to(tl.float32)*0.25)

def backward(q,k,v,b,dy,keep):
    assert q.shape==(1,8192,8,128) and keep in (8,128)
    assert b.shape==(8,512,512) and all(x.is_contiguous() and x.dtype==torch.bfloat16 for x in (q,k,v,b))
    sparse=keep==8
    new=lambda shape,dt=torch.bfloat16:torch.empty(shape,dtype=dt,device=q.device)
    ids=gk=gv=gb=mask=inv=count=dgk=dgv=dgb=None
    with region('prepare'):
        dy=dy.bfloat16().contiguous()
        st=new((2,8,8192),torch.float32)
        dq,dk,dv,db=[torch.empty_like(x) for x in (q,k,v,b)]
        hk,hv=new((8,8192,128)),new((8,8192,192))
    if sparse:
        with region('reroute'):
            ids=g.routes(q,k,b,keep).contiguous()
            mask=new((8,128,128),torch.uint8).fill_(1).scatter_(-1,ids,0)
            inv,count=new((8,128,128),torch.int32),new((8,128),torch.int32)
            _inverse[(8,128)](mask,inv,count,num_warps=1)
        with region('repool'):
            gk=k.view(128,64,128).mean(1)
            gv=v.view(128,64,192).mean(1)
            gb=b.view(8,512,128,4).mean(-1)
            dgk,dgv,dgb=new((8,128,128)),new((8,128,192)),torch.empty_like(gb)
            db.zero_()
    for deriv,label in [(False,'stats'),(True,'dq_db')]:
        with region(label):
            _row[(8,128)](q,k,v,b,dy,ids,gk,gv,gb,mask,st,dq,db,dgb,keep,deriv,num_warps=8,num_stages=1)
    with region('dk_dv'):
        _col[(8,256)](q,k,v,b,dy,mask,inv,count,st,hk,hv,sparse,False,num_warps=8,num_stages=1)
    if sparse:
        with region('gist_kv'):
            _col[(8,4)](q,gk,gv,gb,dy,mask,inv,count,st,dgk,dgv,True,True,num_warps=8,num_stages=1)
    with region('reduce'):
        _reduce[(dk.numel()//512,)](hk,dgk,dk,128,sparse)
        _reduce[(dv.numel()//512,)](hv,dgv,dv,192,sparse)
        if sparse:_bias[(db.numel()//512,)](db,dgb)
    calls[keep]+=1
    return dq,dk,dv,db

class Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,b,dtype,keep):
        ctx.save_for_backward(q,k,v,b)
        ctx.keep=keep
        return g.fused(q,k,v,b,dtype,keep)
    @staticmethod
    def backward(ctx,dy):
        with torch.autocast('cuda',enabled=False):
            return (*backward(*ctx.saved_tensors,dy,ctx.keep),None,None)

def train_core(q,k,v,b,dtype,keep):
    return Core.apply(q.bfloat16().contiguous(),k.bfloat16().contiguous(),v.bfloat16().contiguous(),b,dtype,keep)
