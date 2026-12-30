"""P41. Full reference is the frozen P39 code, truncated before its driver."""
import reference as R
import tailcheck, strict
use_tiles=True
use_packed=True
check_tail=False
import torch, numpy as np, time, math, json, gc
from torch.nn import functional as F
from types import MethodType
from alphagenome_pytorch import layers
from pilot17.kernels import fused,_att
from tiles import _tiles
from collections import defaultdict
ag=R.model.ag
from shapes import Layout
layout=Layout(ag)
last=R.blocks[-1]
native=[(b['attn_bias'].forward,b['mha'].forward) for b in R.blocks]
old=np.load('../pilot39/candidates.npz')
np.testing.assert_array_equal(old['variant_id'],R.base['variant_id'])
np.testing.assert_array_equal(old['states'],R.base['states'])
np.testing.assert_array_equal(old['names'],['BC0','B1','B2','B3','C1','C2','C3'])
Y39=old['y'][[0,4,5,6]]
np.testing.assert_array_equal(Y39[0],R.base['ssa'])
events=None
def tick(name):
    if events is not None:
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        events.append((name,e))
def stage(name):
    def start(m,args):tick('+'+name)
    def end(m,args,out):tick('-'+name)
    return start,end
def hooks():
    handles=[]
    for name,mods in [('encoder',[ag.encoder]),('bias',[b['attn_bias'] for b in R.blocks]),
                      ('mha',[b['mha'] for b in R.blocks]),('decoder',[ag.decoder]),
                      ('embedding',[ag.embedder_1bp,ag.embedder_128bp] if cfg=='A' else [])]:
        start,end=stage(name)
        for m in mods:handles.extend([m.register_forward_pre_hook(start),m.register_forward_hook(end)])
    return handles
def timing():
    d=defaultdict(float); starts={}
    for name,e in events:
        if name[0]=='+':starts[name[1:]]=e
        else:d[name[1:]]+=starts.pop(name[1:]).elapsed_time(e)
    assert not starts
    return dict(d)

# Retain the original tile coordinates and the full key/value and bias strides.
def multi(q,k,v,b,dtype):
    q,k,v=[t.bfloat16().contiguous() for t in (q,k,v)]
    gk=k.reshape(64,64,128).mean(1)
    gv=v.reshape(64,64,192).mean(1)
    gq=q.reshape(64,64,8,128).mean(1).transpose(0,1)
    gb=b.reshape(8,256,64,4).mean(-1)
    s=(gq@gk.T).float()/math.sqrt(128.)+gb.reshape(8,64,4,64).mean(2)
    ids=s.topk(8,dim=-1,sorted=False).indices.contiguous()
    slots=s.gather(-1,ids).argsort(dim=-1,descending=True,stable=True)
    other=s.scatter(-1,ids,-torch.inf).topk(2,dim=-1).indices
    out=torch.empty((1,4096,1536),device=q.device,dtype=dtype)
    mask=torch.ones_like(s,dtype=torch.uint8,memory_format=torch.contiguous_format).scatter_(-1,ids,0)
    _att[(8,64)](q,k,v,b,ids,gk,gv,gb,mask,out,4096,8,num_warps=4,num_stages=1)
    alts=torch.empty((3,128,1536),device=q.device,dtype=dtype)
    global use_tiles
    refs=[]
    for j,(a,c) in enumerate(R.swaps[1:]):
        sel=ids.scatter(-1,slots[...,a-1:a],other[...,c-9:c-8]).contiguous()
        mask.fill_(1).scatter_(-1,sel,0)
        if use_tiles:
            _tiles[(8,2)](q,k,v,b,sel,gk,gv,gb,mask,alts[j],4096,8,num_warps=4,num_stages=1)
        if check_tail or not use_tiles:
            ref=torch.empty_like(out)
            _att[(8,64)](q,k,v,b,sel,gk,gv,gb,mask,ref,4096,8,num_warps=4,num_stages=1)
            if check_tail:
                R.candidate=j+1
                ref39=R.fused(q,k,v,b,dtype,8,True)
                assert torch.equal(ref39[:,R.lo:R.hi],ref[:,R.lo:R.hi])
                if use_tiles and not torch.equal(ref[:,1984:2112],alts[j:j+1]):
                    print("tile difference",j,(ref[:,1984:2112]-alts[j:j+1]).float().norm().item())
                    use_tiles=False
            refs.append(ref[:,1984:2112])
    if not use_tiles:alts=torch.cat(refs)
    return out,alts[:,R.lo-1984:R.hi-1984]

def mha(self,x,attention_bias,compute_dtype=None):
    global extra
    dtype=compute_dtype or x.dtype
    h=self.norm(x.to(dtype))
    q=R.apply_rope(self.norm_q(self.q_proj(h).view(2,4096,8,128)),inplace=True)
    k=R.apply_rope(self.norm_k(self.k_proj(h).view(2,4096,1,128)),inplace=True)
    v=self.norm_v(self.v_proj(h).view(2,4096,1,192))
    with torch.autocast('cuda',enabled=False):
        args=[(q[i:i+1],k[i:i+1],v[i:i+1],attention_bias[i],dtype) for i in range(2)]
        if cfg=='D' and self is last['mha']:
            ys,alts=zip(*(multi(*a) for a in args))
            extra=(torch.stack(alts,1).flatten(0,1),x,torch.cat(ys))
        else:ys=[fused(*a,64 if cfg=='B' else 8) for a in args]
        y=torch.cat(ys)
    return self.final_norm(self.linear_embedding(y))

def setmode(key,ref=False):
    global cfg
    cfg=key
    for b,(bias,att) in zip(R.blocks,native):
        b['attn_bias'].forward=bias if key=='A' else MethodType(R.compact,b['attn_bias'])
        m=b['mha']
        m.forward=att if key=='A' else MethodType(R.mha if ref and key in 'CD' else mha,m)
        m.calls=0

def inputs(r):
    pos=int(r.gpos)
    start=(pos-98304)//32*32
    seq=R._window_onehot(R.fa,r.Chromosome,start,start+196608,163840)
    off=163840+pos-start
    R.lo,R.hi=(off-1024)//128,(off+1151)//128
    assert R.lo==2040 and R.hi in (2056,2057)
    assert seq[off,'ACGT'.index(r.Ref)]==1
    xs=[]
    for base in (r.Ref,r.Alt):
        x=seq.copy(); x[off]=0; x[off,'ACGT'.index(base)]=1; xs.append(x)
    bins=np.arange((pos-1024-start)//32,(pos+1024-start+31)//32)
    # Coordinates relative to the 212992 bp decoder crop.
    spans={1:(8192+32*int(bins[0]),8192+32*(int(bins[-1])+1))}
    for s in (1,2,4,8,16,32,64):
        l,h=spans[s]
        spans[2*s]=((l-2)//2-2,(h+3)//2+2)
    assert spans[128]==(R.lo-1216-6,R.hi-1216+6)
    return torch.as_tensor(np.stack(xs),device='cuda').permute(0,2,1),bins,spans

def record(log,key,t):
    if log is not None:log[key]=t.detach().clone()
def trace_full(spans,log):
    hs=[]
    def capture(name,l,h):
        def save(m,args,out):record(log,name,out[...,l:h])
        return save
    for s,block in zip(ag.decoder.bin_sizes,ag.decoder.up_blocks):
        l,h=spans[s]
        hs.append(block.register_forward_hook(capture(str(s),l,h)))
        hs.append(block.pointwise.register_forward_hook(capture('skip'+str(s),l-2,h+2)))
    hs.append(ag.embedder_128bp.register_forward_hook(capture('e128',R.lo-1216,R.hi-1216)))
    hs.append(ag.embedder_1bp.register_forward_hook(capture('e1',*spans[1])))
    return hs
def decode(t,inter,spans,log):
    org=R.model._org(t.shape[0],t.device)
    n=t.shape[0]//2
    x=t
    tick('+decoder')
    for s,b in zip(ag.decoder.bin_sizes,ag.decoder.up_blocks):
        l,h=spans[s]
        a,z=spans[s*2]
        skip=inter['bin_size_'+str(s)][...,l-2:h+2]
        skip=b.pointwise(skip.contiguous())
        record(log,'skip'+str(s),skip.repeat(n,1,1) if log is not None else skip)
        x=b.conv_in(x)+x[:,:skip.shape[1]]
        # Discard two invalid outputs at each boundary, then preserve the global repeat phase.
        start=l-2-2*(a+2)
        x=x[...,2:-2].repeat_interleave(2,dim=2)[...,start:start+h-l+4]*b.residual_scale
        x=(x.unflatten(0,(n,2))+skip).flatten(0,1)
        x=(x+b.conv_out(x))[...,2:-2].contiguous()
        record(log,str(s),x)
    tick('-decoder')
    tick('+embedding')
    e128=ag.embedder_128bp(t[...,6:-6],org)
    record(log,'e128',e128)
    m=ag.embedder_1bp
    l,h=spans[1]
    start=l-(R.lo-1216)*128
    up=m.project_skip(e128).repeat_interleave(128,dim=2)[...,start:start+h-l]
    e1=layers.gelu(m.norm(m.project_in(x)+up)+m.organism_embed(org).unsqueeze(2))
    record(log,'e1',e1)
    tick('-embedding')
    tick('+pool')
    e=F.avg_pool1d(e1,32,32)
    tick('-pool')
    return e
@torch.no_grad()
def forward(r,full=False,log=None):
    global extra
    seq,bins,spans=inputs(r)
    layout.switch(cfg!="A" and not full)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tick('+backbone')
        t,pair,inter,L=R.model.lower(seq,9)
        if full or cfg=='A':
            record(log,'trunk',t[:,R.lo-6:R.hi+6].transpose(1,2))
            tick('-backbone')
            hs=trace_full(spans,log) if log is not None else []
            tick('+upper')
            e=R.model.upper(t,pair,inter,L,9)
            tick('-upper')
            for hook in hs:hook.remove()
            e=e[:,:,bins]
        else:
            t=t[:,R.lo-6:R.hi+6].transpose(1,2).contiguous()
            if cfg=='D':
                global use_packed
                y,res,y0=extra;extra=None
                if use_packed:
                    vals=[] if check_tail else None
                    u=tailcheck.packed(res,y,last,vals)
                if not use_packed or check_tail:
                    ls=[] if check_tail else None
                    def fulls():
                        for alt in y.split(2):
                            z=y0.clone()
                            z[:,R.lo:R.hi].copy_(alt)
                            yield z
                    true=tailcheck.exact(res,fulls(),last,ls)
                    if check_tail and use_packed:
                        for name,v,a in zip(['res','attention','proj','hidden','trunk'],vals,ls):
                            print('tail',name,v.dtype,a.dtype,(v-a).float().norm().item())
                        if not torch.equal(true,u):use_packed=False
                    if not use_packed:u=true
                other=t.repeat(3,1,1)
                other[...,6:-6]=u.transpose(1,2)
                t=torch.cat([t,other])
            record(log,'trunk',t)
            tick('-backbone')
            tick('+upper')
            e=decode(t,inter,spans,log)
            tick('-upper')
        record(log,'pool',e)
        tick('+readout')
        vals=[]
        for j in range(len(e)):
            out=R.model.forward_convs_on_emb(e[j:j+1],*R.p).float()[0]
            vals.append(out.clamp_min(0).sum(0).cpu().numpy().reshape(51,64).mean(1))
        tick('-readout')
    return np.stack(vals).reshape(-1,2,51)

def diff(a,b):
    a=a.astype(float);b=b.astype(float)
    return float(np.linalg.norm(b-a)/np.linalg.norm(a)),float(abs(b-a).max()),int(np.count_nonzero(a!=b))
def compare(ref,v,key,limit):
    err=diff(ref,v)
    print(key,err,flush=True)
    assert err[0]<limit,(key,err)
def repair(mode,r,k):
    layout.switch(False)
    setmode(mode,True)
    R.candidate=k
    spans=inputs(r)[2]
    with strict.audit(layout,spans,k) as refs:
        forward(r,True)
    changed=strict.reconcile(layout,refs)
    assert changed,('unexplained discrepancy',mode,k)

def verify():
    global check_tail
    R.config='C';R.checked=[];R.changed=[]
    # Readout width 64 when the variant coincides with a 32bp boundary, otherwise 65.
    reps=list({int(r.gpos)%32==0:i for i,r in enumerate(R.rows)}.values())
    print('alignments',reps)
    setmode("B")
    layout.trace()
    forward(R.rows[reps[0]],True)
    layout.finish()
    with open("layouts.json","w") as f:json.dump(layout.width,f)
    checks=[]
    for i in reps:
        for mode in 'ABCD':
            setmode(mode)
            local={}
            check_tail=mode=="D"
            y=forward(R.rows[i],log=local)
            check_tail=False
            print("tail flags",use_tiles,use_packed)
            setmode(mode,True)
            for k in range(len(y)):
                R.candidate=k
                full={}
                ref=forward(R.rows[i],True,full)[0]
                assert local.keys()==full.keys()
                if mode!='B':
                    np.testing.assert_array_equal(ref,R.base['original'][i] if mode=='A' else Y39[k,i])
                if any(not torch.equal(v,local[name][2*k:2*k+2]) for name,v in full.items()):
                    repair(mode,R.rows[i],k)
                    setmode(mode)
                    y=forward(R.rows[i],log=local)
                    setmode(mode,True)
                for name in full:
                    v=local[name][2*k:2*k+2]
                    a=full[name]
                    d=(v.float()-a.float())
                    rel=(d.norm()/a.float().norm()).item()
                    mx=d.abs().max().item()
                    checks.append([mode,k,i,name,rel,mx])
                    if mx: print('activation difference',checks[-1])
                    assert mx==0,(mode,k,name,rel,mx)
                compare(ref,y[k],('trace',mode,k,i),.001)
    R.pd.DataFrame(checks,columns='mode candidate index layer relL2 maxabs'.split()).to_csv('activations.tsv',sep='\t',index=False)
    print('intermediate checks',len(checks))
    # Full B has no archive. Validate on every row before any timing.
    preds={}
    targets={'A':R.base['original'][None],'C':Y39[:1],'D':Y39}
    setmode('B')
    targets['B']=np.stack([forward(r,True)[0] for r in R.rows])[None]
    for mode in 'ABCD':
        setmode(mode)
        vals=[]
        for i,r in enumerate(R.rows):
            v=forward(r)
            for k,goal in enumerate(targets[mode][:,i]):
                if not np.array_equal(v[k],goal):
                    print('mismatch',mode,k,i,diff(goal,v[k]))
                    assert mode!='A'
                    repair(mode,r,k)
                    setmode(mode)
                    v=forward(r)
                    np.testing.assert_array_equal(v[k],goal)
            vals.append(v)
            if i%32==31:print('verification',mode,i+1)
        vals=np.stack(vals,axis=1)
        preds[mode]=vals;preds['full'+mode]=targets[mode]
        np.savez('verification.npz',**preds)
        for k,(a,v) in enumerate(zip(targets[mode],vals)):
            np.testing.assert_array_equal(a,v)
            for al in [0,1]:compare(a[:,al],v[:,al],(mode,k,al),.001)
            compare(R.delta(a),R.delta(v),(mode,k,'delta'),.01)
    np.testing.assert_array_equal(preds['C'][0],preds['D'][0])
    with open("layouts.json","w") as f:json.dump(layout.width,f)
    return preds
def benchmark(preds):
    global events
    for mode in 'ABCD':
        setmode(mode)
        gc.collect();torch.cuda.empty_cache()
        for i in range(3):forward(R.rows[i])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        hs=hooks()
        ys=[];secs=[];parts=[]
        for i,r in enumerate(R.rows):
            events=[]
            torch.cuda.synchronize()
            start=time.perf_counter()
            ys.append(forward(r))
            torch.cuda.synchronize()
            secs.append(time.perf_counter()-start)
            parts.append(timing());events=None
            if i%32==31:print('timed',mode,i+1,np.mean(secs))
        for h in hs:h.remove()
        y=np.stack(ys,axis=1)
        np.testing.assert_array_equal(y,preds[mode])
        peak=torch.cuda.max_memory_allocated()/2**30
        reserved=torch.cuda.max_memory_reserved()/2**30
        np.savez(mode+'.npz',y=y,seconds=secs,peak=peak,reserved=reserved,states=old['states'],variant_id=old['variant_id'],alleles=old['alleles'])
        tab=R.pd.DataFrame(parts)
        tab.to_csv(mode+'.tsv',sep='\t',index=False)
        print('summary',mode,np.mean(secs)*1000,peak,reserved,tab.mean().to_dict())
if __name__=='__main__':
    preds=verify()
    print('verified all references')
    benchmark(preds)
