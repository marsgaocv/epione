import torch
from torch.nn import functional as F
import reference as R

def tail(x,y,m,stats):
    a=m['mha']
    proj=a.linear_embedding(y)
    hidden=x+a.final_norm(proj)
    t=hidden+m['mlp'](hidden)
    if stats is not None:stats.extend([x,y,proj,hidden,t])
    return t

def packed(res,y,m,stats):
    n=3*(R.hi-R.lo)
    def pack(a):
        return F.pad(a.reshape(3,2,-1,1536).transpose(0,1).flatten(1,2),(0,0,0,4096-n))
    def unpack(a):
        return a[:,:n].unflatten(1,(3,R.hi-R.lo)).transpose(0,1).flatten(0,1)
    ls=[] if stats is not None else None
    out=tail(pack(res[:,R.lo:R.hi].repeat(3,1,1)),pack(y),m,ls)
    if stats is not None:stats.extend([unpack(t) for t in ls])
    return unpack(out)

def exact(res,ys,m,stats):
    ls=[] if stats is not None else None
    out=[]
    for y in ys:
        out.append(tail(res,y,m,ls)[:,R.lo:R.hi])
    if stats is not None:stats.extend([torch.cat([v[:,R.lo:R.hi] for v in ls[k::5]]) for k in range(5)])
    return torch.cat(out)
