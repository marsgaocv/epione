"""P28 timing. All modifications are process-local event probes."""
import collections,contextlib,inspect,math,os,time
from pathlib import Path
import torch,numpy as np
import train as p
import grad28 as g
from pilot17 import kernels
from train import r,q
cuda=torch.cuda

# Non-overlapping CUDA stream intervals. Backward graph ownership is assigned
# innermost-first by tracing from module outputs up to module inputs.
class Trace:
    def __init__(self,detail):
        self.detail=detail
        self.phase='f'
        self.events=[]
        self.stack=[]
        self.tagged=set()
        self.count=collections.Counter()
        self.key=None
    def mark(self,k):
        key=self.phase+'_'+k
        if key==self.key:return
        e=cuda.Event(enable_timing=True)
        e.record()
        self.events.append((key,e))
        self.key=key
    def start(self,k):
        self.stack.append(self.key)
        self.mark(k)
    def end(self):
        self.mark(self.stack.pop()[2:])
    def own(self,y,k,bound=()):
        if self.phase!='f' or not self.detail:return
        stop={x.grad_fn for x in bound if torch.is_tensor(x)}
        todo=[y.grad_fn] if torch.is_tensor(y) else []
        while todo:
            fn=todo.pop()
            if fn is None or fn in stop or fn in self.tagged:continue
            self.tagged.add(fn)
            fn.register_prehook(lambda grads,key=k:self.mark(key))
            todo.extend(t for t,_ in fn.next_functions)
    def finish(self):
        self.mark('end')
        cuda.synchronize()
        result=collections.Counter()
        for (key,e),(_,next_e) in zip(self.events,self.events[1:]):
            result[key]+=e.elapsed_time(next_e)
        assert not self.stack
        return result

@contextlib.contextmanager
def probes(model,fine):
    hooks=[]
    def monitor(module,label):
        if module is None:return
        def pre(m,args):T.start(label)
        def post(m,args,y):
            T.end()
            T.own(y,label,args)
        hooks.append(module.register_forward_pre_hook(pre))
        hooks.append(module.register_forward_hook(post,always_call=True))
    for block in model.ag.tower.blocks:
        m=block['mha']
        monitor(block['pair_update'],'pair')
        monitor(block['attn_bias'],'bias')
        monitor(m,'mha_other')
        monitor(block['mlp'],'ffn')
        for mod in (m.q_proj,m.k_proj,m.v_proj):monitor(mod,'qkv')
        for layer in (m.q_proj,m.v_proj,block['mlp'].fc1,block['mlp'].fc2):
            monitor(layer.lora_A,'lora')
            monitor(layer.lora_B,'lora')
    for mod in (model.ag.embedder_128bp,model.ag.decoder,model.ag.embedder_1bp):
        monitor(mod,'decoder')
    core,head,routes,fused=g.train_core,g.head,g.routes,g.fused
    def core_probe(a,b,c,d,dtype,keep):
        T.count[T.phase+'_calls']+=1
        T.start('core')
        try:
            y=core(a,b,c,d,dtype,keep)
            T.own(y,'core',(a,b,c,d))
            return y
        finally:T.end()
    def timed(fn,label):
        def call(*args):
            T.start(label)
            try:return fn(*args)
            finally:T.end()
        return call
    # Insert timing boundaries only. The launched Triton JIT function is unchanged.
    src=inspect.getsource(fused).replace('        gk=k.reshape','        T.start("pool")\n        gk=k.reshape').replace('        scores=', '        T.end()\n        T.start("route")\n        scores=').replace('    else:', '        T.end()\n    else:')
    ns=dict(vars(kernels),T=proxy)
    exec(src,ns)
    g.fused=ns['fused']
    q.fused=core_probe
    g.routes=timed(routes,'reroute')
    g.head=timed(head,'rebuild')
    if fine:
        g.head=breakdown(head)
    try:yield
    finally:
        g.fused=fused
        g.routes=routes
        g.head=head
        q.fused=core
        for hook in hooks:hook.remove()

class Proxy:
    def __getattr__(self,k):return getattr(T,k)
proxy=Proxy()

def breakdown(head):
    # Additional diagnostic passes split the head replay and its inner autograd.
    def part(key,fn):
        T.start(key)
        try:return fn()
        finally:T.end()
    def inner(out):
        todo=[out.grad_fn]
        seen=set()
        while todo:
            fn=todo.pop()
            if fn is None or fn in seen:continue
            seen.add(fn)
            name=fn.name()
            label='pointwise'
            for pattern,k in [('MmBackward','matmul'),('BmmBackward','matmul'),('MeanBackward','gist_pool'),('IndexSelectBackward','gather'),('GatherBackward','gather'),('ExpandBackward','expand'),('SoftmaxBackward','softmax')]:
                if pattern in name:label=k
            fn.register_prehook(lambda grads,key=label:T.mark('grad_'+key))
            todo.extend(f for f,_ in fn.next_functions)
        return out
    # Wrap existing expressions, preserving operation order, autocast and shape.
    s=inspect.getsource(head)
    for expr,key in [('b.repeat_interleave(16,0).repeat_interleave(16,1)','expand'),
                     ('bias.repeat_interleave(16,1).repeat_interleave(16,2)','expand'),
                     ('grid.gather(2,ids[:,None,:,None].expand(-1,4,-1,4)).flatten(2)','gather'),
                     ('pick(k)','gather'),('pick(v)','gather'),
                     ('k.view(c,64,128).mean(1)','gist_pool'),('v.view(c,64,192).mean(1)','gist_pool'),
                     ('grid.mean(3)','gist_pool'),('logits.softmax(-1)','softmax')]:
        assert expr in s
        s=s.replace(expr,'part("'+key+'",lambda: '+expr+')')
    ns=dict(vars(g),part=part)
    # Time the unchanged @ expressions as a subset of the replay.
    import ast
    class MatmulProbe(ast.NodeTransformer):
        def visit_BinOp(self,node):
            self.generic_visit(node)
            if not isinstance(node.op,ast.MatMult):return node
            probe=ast.parse('part("replay_mm",lambda: None)',mode='eval').body
            probe.args[1].body=node
            return probe
    tree=MatmulProbe().visit(ast.parse(s))
    exec(compile(ast.fix_missing_locations(tree),'<head events>','exec'),ns)
    def traced(*args):
        T.start('rebuild')
        out=ns['head'](*args)
        T.end()
        return inner(out)
    return traced

def reference(arm,mode):
    # A single-head full-grid reference, zero upstream gradients for other
    # heads. Avoid materializing all eight dense references simultaneously.
    n=4096<<mode[0]
    keep=mode[1]
    c=n//64
    q0,k,v,b=[torch.randn(*shape,device='cuda',dtype=torch.bfloat16,requires_grad=True)
           for shape in ((1,n,8,128),(1,n,1,128),(1,n,1,192),(8,n//16,n//16))]
    out=g.train_core(q0,k,v,b,torch.bfloat16,keep).view(n,8,192)
    dy=torch.randn_like(out[:,0])
    args=(q0,k,v,b)
    grads=torch.autograd.grad(out[:,0],args,dy)
    Q,K,V,B=q0[0,:,0],k[0,:,0],v[0,:,0],b[0]
    score=g.cap(Q@K.T,B.repeat_interleave(16,0).repeat_interleave(16,1))
    if keep<c:
        ids=g.routes(q0.detach(),k.detach(),b.detach(),keep)[0]
        mask=torch.zeros(c,c,device='cuda',dtype=torch.bool).scatter_(1,ids,True).repeat_interleave(64,0)
        raw=score.masked_fill(~mask.repeat_interleave(64,1),-torch.inf)
        gist=g.cap(Q@K.reshape(c,64,128).mean(1).T,B.reshape(n//16,c,4).mean(-1).repeat_interleave(16,0))
        score=torch.cat([raw,(gist+math.log(64)).masked_fill(mask,-torch.inf)],1)
        V=torch.cat([V,V.reshape(c,64,192).mean(1)])
    ref=score.softmax(-1).bfloat16()@V
    actual=torch.autograd.grad(ref,args,dy)
    with torch.no_grad():
        err=[((x.float()-y.float()).norm()/y.float().norm()).item() for x,y in zip((out[:,0],*grads),(ref,*actual))]
    r.record('reference',arm=arm,error=err)
    assert err[0]<.01 and max(err[1:])<.03

def batch(j,kind):
    global T
    detail=kind in ('detail','fine')
    torch.manual_seed(0)
    model.zero_grad(set_to_none=True)
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    tic=time.perf_counter()
    stats=collections.Counter()
    counts=collections.Counter()
    losses=[]
    with p.replace(model,p.mode):
        for i in order[j*8:(j+1)*8]:
            T=Trace(detail)
            T.mark('cache')
            feats=panel.features(i)
            T.mark('decoder')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=model.upper(*feats,0)
            del feats
            T.own(h,'decoder')
            T.mark('data')
            idx=cells[0,i]
            z=torch.from_numpy(ds.embedding[idx])[None].cuda()
            y=torch.from_numpy(panel.targets[i][idx].toarray().T.copy())[None].cuda()
            T.mark('readout')
            pred=p.forward(model,None,h,z)[0]
            T.own(pred,'readout',(h,))
            T.mark('loss')
            pred,target=pred.float().clone(),y.float().clone()
            main=r.poisson_multinomial_torch(pred,target,total_weight=.2)/8
            extra=main.new_zeros(())
            if which[0,i]>=0:
                raw=p.within_kl(pred,target,half,32)
                extra=(main.detach()/raw.detach().clamp_min(1e-6))*raw
            loss=main+extra
            T.own(loss,'loss')
            T.phase='b'
            T.mark('loss')
            loss.backward()
            stats.update(T.finish())
            counts.update(T.count)
            T.tagged.clear()
            losses.append(loss.item())
            del h,loss,main,extra,pred,target
    norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True).item()
    cuda.synchronize()
    wall=(time.perf_counter()-tic)*1000
    peak=r.peak()
    norms=[x.grad.norm().item() for x in params.values()]
    assert len(norms)==80 and min(norms)>0 and np.isfinite(norms).all()
    if detail:assert counts['f_calls']==72
    if kind=='clean':
        checks[j]=(losses,norms,[x.grad.detach().cpu().clone() for x in params.values()])
    elif detail:
        prev,old,ref=checks[j]
        np.testing.assert_array_equal(losses,prev)
        # The P28 BF16 backward uses indexed reductions. Retain all deviations
        # and test gradients directly against the uninstrumented computation.
        diff=np.array([(x.grad.detach().cpu()-v).float().norm().item() for x,v in zip(params.values(),ref)])
        rel=np.linalg.norm(diff)/np.linalg.norm(old)
        r.record('agreement',arm=arm,batch=j,kind=kind,rel=float(rel),per_tensor=(diff/old).tolist(),
                 norm_gap=(np.array(norms)-old).tolist(),norm_ref=old)
        assert rel<.03 and np.isfinite(diff).all()
    r.record('batch',arm=arm,kind=kind,batch=j,wall=wall,peak=peak,parts=dict(stats),counts=dict(counts),grad=norm,loss=sum(losses))

half=torch.arange(64,device='cuda')//32
assert cuda.device_count()==1 and 'L40S' in cuda.get_device_name()
with np.load(p.SRC/'sampling.npz') as ref:
    cells,which=ref['cells'],ref['triples']
order=np.random.default_rng((0,0)).permutation(256)[:64]
for arm,name in zip('ABC',['F524','F1','S6']):
    p.mode=next(k for k,v in q.methods.items() if v==name)
    torch.manual_seed(0)
    reference(arm,p.mode)
    cuda.empty_cache()
    torch.manual_seed(0)
    model,fp=q.load_axis()
    params=p.enable(model)
    ds,ids,_=p.setup()
    panel=p.Panel(model,ds,ids,sorted(order))
    # Reproduce the P28 memory / disk split by original window index.
    for i in sorted(order):
        if i>=int(18*2**30/((801767424 if p.mode[0] else 776601600))):
            panel.space=0
        panel.features(i)
    assert len(panel.cnn)==64
    r.record('ready',arm=arm,checkpointing=model.ag.tower.gradient_checkpointing,
             disk=sum(isinstance(x,Path) for x in panel.cnn.values()))
    checks={}
    for j in range(2):batch(j,'warm')
    for j in range(2,8):batch(j,'clean')
    with probes(model,False):
        for j in range(2,8):batch(j,'detail')
    with probes(model,True):
        for j in range(2,4):batch(j,'fine')
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    assert r.fingerprint(model)==fp
    r.record('verified',arm=arm,hits=panel.hits)
    for item in panel.cnn.values():
        if isinstance(item,Path):item.unlink()
    del ds,panel,params,model
    cuda.empty_cache()
