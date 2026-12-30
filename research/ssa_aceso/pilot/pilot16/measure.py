"""Uncached original mouse inference. Timing, memory and profiler run separately."""
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import alphagenome_pytorch.attention as attn
from pilot11a.train import setup, LOG, r
from pilot13.train import forward

cuda=torch.cuda
out=r.OUT
parts=['encoder','qkv','dense','output_proj','pair','bias','ffn','other','embedding128','decoder','embedding1_pool','readout']
tower=parts[1:8]


def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False))


@contextmanager
def boundaries(model,mark):
    # One active interval at any time. MHA itself is never added as a parent.
    hooks=[]
    ag=model.ag
    def pre(mod,k):
        hooks.append(mod.register_forward_pre_hook(lambda *_:mark(k)))
    def post(mod,k):
        hooks.append(mod.register_forward_hook(lambda *_:mark(k)))
    post(ag.encoder,'other')
    for block in ag.tower.blocks:
        for key,k in [('pair_update','pair'),('attn_bias','bias'),('mlp','ffn')]:
            if block[key] is not None:
                pre(block[key],k)
                post(block[key],'other')
        m=block['mha']
        for proj in [m.q_proj,m.k_proj,m.v_proj]:
            pre(proj,'qkv')
            post(proj,'other')
        pre(m.linear_embedding,'output_proj')
        post(m.linear_embedding,'other')
    pre(ag.embedder_128bp,'embedding128')
    pre(ag.decoder,'decoder')
    post(ag.decoder,'embedding1_pool')
    # Installed MHABlock calls apply_rope twice. The second return starts
    # sequence attention, ending at linear_embedding. Delegate to the original.
    rope=attn.apply_rope
    def observed(x,*args,**kwargs):
        y=rope(x,*args,**kwargs)
        if x.shape[2]==1:
            mark('dense')
        return y
    attn.apply_rope=observed
    try:
        yield
    finally:
        attn.apply_rope=rope
        for h in hooks:
            h.remove()


def infer(model,x,z,mark=None):
    if mark:
        mark('encoder')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=model.forward_seq_to_emb(x)
    if mark:
        mark('readout')
    p=forward(model,None,h,z)[0]
    if mark:
        mark(None)
    return p


def check(labels):
    assert set(labels)==set(parts) and labels.count('dense')==9 and labels.count('qkv')==27
    assert labels.count('pair')==5 and labels.count('bias')==labels.count('ffn')==9


def timed(model,samples,mode,rep):
    rows=[]
    names=[]
    events=[cuda.Event(enable_timing=True) for _ in range(256)]
    def mark(k):
        events[len(names)].record()
        if k:
            names.append(k)
    from contextlib import nullcontext
    with boundaries(model,mark) if mode=='segments' else nullcontext():
        for i,(x,z) in enumerate(samples):
            x,z=x.cuda(),z.cuda()
            cuda.synchronize()
            names.clear()
            if mode=='plain':
                cuda.reset_peak_memory_stats()
                base=cuda.memory_allocated()
                mark('plain')
                y=infer(model,x,z)
                mark(None)
            else:
                y=infer(model,x,z,mark)
            cuda.synchronize()
            total=events[0].elapsed_time(events[len(names)])
            row=dict(rep=rep,window=i,mode=mode,total=total)
            if mode=='segments':
                check(names)
                for j,k in enumerate(names):
                    row[k]=row.get(k,0.)+events[j].elapsed_time(events[j+1])
                row['tower']=sum(row[k] for k in tower)
                assert abs(sum(row[k] for k in parts)-total)<.1
            else:
                row.update(base=base,peak=cuda.max_memory_allocated(),reserved=cuda.max_memory_reserved())
            rows.append(row)
            del x,z,y
    r.record('timed',mode=mode,rep=rep,mean_ms=float(np.mean([v['total'] for v in rows])))
    return rows


def memory(model,samples):
    allrows=[]
    rows=[]
    def mark(k):
        if rows:
            rows[-1].update(peak=cuda.max_memory_allocated(),reserved=cuda.max_memory_reserved(),
                            end=cuda.memory_allocated())
        if k:
            cuda.reset_peak_memory_stats()
            rows.append(dict(name=k,start=cuda.memory_allocated()))
    with boundaries(model,mark):
        for x,z in samples:
            x,z=x.cuda(),z.cuda()
            cuda.synchronize()
            rows=[]
            y=infer(model,x,z,mark)
            cuda.synchronize()
            check([a['name'] for a in rows])
            allrows.append(rows)
            del x,z,y
    save('memory.json',allrows)
    r.record('memory',windows=len(allrows),peak=max(a['peak'] for rows in allrows for a in rows))


def history(model,x,z):
    # Reconstruct concurrent active blocks, using allocator sizes and frees.
    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    base=cuda.memory_allocated()
    cuda.memory._record_memory_history(enabled='all',context='all',stacks='python',max_entries=100000)
    try:
        y=infer(model,x,z)
        cuda.synchronize()
        peak=cuda.max_memory_allocated()
        tr=cuda.memory._snapshot()['device_traces'][cuda.current_device()]
    finally:
        cuda.memory._record_memory_history(enabled=None)
    active={}
    high=live=base
    largest=[]
    def describe(a):
        frames=[f"{Path(f['filename']).name}:{f['line']} {f['name']}" for f in a.get('frames',[])
                if 'torch/nn/modules/module.py' not in f['filename']]
        return [a['size'],frames[:9]]
    for e in tr:
        if e['action']=='alloc':
            live+=e['size']
            active[e['addr']]=e
            if live>high:
                high=live
                largest=sorted(active.values(),key=lambda a:-a['size'])[:20]
                trigger=e
        elif e['action']=='free_requested':
            live-=e['size']
            active.pop(e['addr'],None)
    save('live.json',dict(base=base,peak=peak,reconstructed=high,entries=len(tr),
         trigger=describe(trigger),largest=[describe(a) for a in largest]))
    r.record('history',actual=peak,replay=high,trigger=describe(trigger))


def profile_ops(model,x,z):
    from torch.profiler import profile, ProfilerActivity, record_function
    from torch.autograd import DeviceType
    span=None
    def mark(k):
        nonlocal span
        if span is not None:
            span.__exit__(None,None,None)
        span=record_function('P16/'+k) if k else None
        if span is not None:
            span.__enter__()
    cuda.synchronize()
    with boundaries(model,mark),profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                                        profile_memory=True,record_shapes=False) as prof:
        for _ in range(3):
            y=infer(model,x,z,mark)
            cuda.synchronize()
            del y
    times=Counter()
    ops=defaultdict(Counter)
    kernels=Counter()
    counts=Counter()
    for e in prof.events():
        if e.device_type==DeviceType.CUDA:
            kernels[e.name]+=e.device_time_total/3000
        elif e.device_type==DeviceType.CPU:
            owner=e
            while owner is not None and not owner.name.startswith('P16/'):
                owner=owner.cpu_parent
            if owner is None:
                continue
            k=owner.name[4:]
            times[k]+=e.self_device_time_total/3000
            ops[k][e.name]+=e.self_device_time_total/3000
            if k=='dense':
                counts[e.name]+=1
    save('profiler.json',dict(ms=times,ops={k:v.most_common(18) for k,v in ops.items()},
                              kernels=kernels.most_common(25),dense_counts=counts))
    r.record('profiler',ms=times,kernels=len(kernels))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert 'L40S' in cuda.get_device_name()
    ds,ids,_=setup()
    samples=[]
    for i in range(256,320):
        x,rc,_,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None]))
    del ds
    model=r.frozen()
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('setup',gpu=cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
             blocks=len(model.ag.tower.blocks),input=list(samples[0][0].shape),cells=list(samples[0][1].shape))
    x,z=(t.cuda() for t in samples[0])
    for _ in range(10):
        infer(model,x,z)
    cuda.synchronize()
    ref=infer(model,x,z)
    names=[]
    with boundaries(model,lambda k:names.append(k) if k else None):
        test=infer(model,x,z,lambda k:names.append(k) if k else None)
    check(names)
    assert torch.equal(ref,test)
    r.record('checked',counts=dict(Counter(names)),pred=list(ref.shape))
    del ref,test,x,z
    rows=[]
    for rep in range(6):
        for mode in (['plain','segments'] if rep%2==0 else ['segments','plain']):
            rows+=timed(model,samples,mode,rep)
            save('events.json',rows)
    memory(model,samples)
    x,z=(t.cuda() for t in samples[0])
    history(model,x,z)
    profile_ops(model,x,z)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('done',unchanged=True)


if __name__=='__main__':
    main()
