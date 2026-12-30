"""Reproduce full cuDNN accumulation order. No timing, labels or error minimization.
Check equality on the same activations, fall back to the full logical width if needed.
Pack candidates in independent lanes with a zero guard on both sides.
"""
import torch
import torch.nn.functional as F

class Layout:
    def __init__(self,ag):
        self.enabled=False
        self.ops={}
        self.width={}
        self.handles=[]
        for name,m in ag.named_modules():
            if name.startswith(('decoder.','embedder_128bp.','embedder_1bp.')) and isinstance(m,torch.nn.Conv1d):
                self.ops[name]=(m,m.forward)
    def pack(self,f,x,L,r):
        B,C,W=x.shape
        count=B//2
        # No communication between packed candidates. Preserve the native batch of two.
        if count*(W+2*r)>L:
            if count>1:
                return torch.cat([self.pack(f,v,L,r) for v in x.split(2)])
            if W==L:return f(x.contiguous())
            return f(F.pad(x,(0,L-W)))[...,:W].contiguous()
        xx=F.pad(x,(r,r)).view(count,2,C,-1).permute(1,2,0,3).flatten(2)
        yy=f(F.pad(xx,(0,L-xx.shape[2])))
        return yy[...,:count*(W+2*r)].unflatten(-1,(count,W+2*r))[...,r:r+W].permute(2,0,1,3).flatten(0,1).contiguous()

    def check(self,name):
        m,f=self.ops[name]
        r=m.kernel_size[0]//2
        def hook(mod,args,out):
            x=args[0]
            N=x.shape[2]
            # Validate both branch sizes with a common fixed convolution width.
            # Full source contains 212992 bases at 1 bp resolution.
            res=212992//N
            w=2080//res+20
            if 'embedder_128bp' in name or 'project_skip' in name:w=17
            if 'pointwise' in name:w=2080//res+20
            n=1 if 'pointwise' in name else 4
            need=n*(w+2*r)
            lengths=[v for v in (128,256,512,1024,1664,2048,3328,4096,6656,8192,13312,16384,26624,32768,53248,65536,106496) if need<=v<N]+[N]
            # Compare the actual full inputs over multiple disjoint locations.
            # Some rank-eight reductions disagree only on rare BF16 rounding ties.
            for L in lengths:
                if L==N:
                    self.width[name]=N
                    break
                wtest=L-2*r
                stride=max(wtest-2*r,(N-wtest)//32)
                starts=list(range(0,N-wtest+1,stride))+[N-wtest]
                for at in starts:
                    got=self.pack(f,x[...,at:at+wtest].contiguous(),L,r)
                    if not torch.equal(got[...,r:wtest-r],out[...,at+r:at+wtest-r]):break
                else:
                    self.width[name]=L
                    break
            print('layout',name,N,self.width[name],len(lengths),flush=True)
        return hook
    def trace(self):
        for name,(m,f) in self.ops.items():
            self.handles.append(m.register_forward_hook(self.check(name)))
    def finish(self):
        for h in self.handles:h.remove()
        assert self.width.keys()==self.ops.keys()
    def switch(self,active):
        if self.enabled==active:return
        for name,(m,f) in self.ops.items():
            if active:
                L=self.width[name];r=m.kernel_size[0]//2
                m.forward=lambda x,f=f,L=L,r=r:self.pack(f,x,L,r)
            else:m.forward=f
        self.enabled=active
