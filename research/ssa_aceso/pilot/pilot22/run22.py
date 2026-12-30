"""One new routing rule. Keep Pilot 19 kernels, replay and measurement protocol."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot19'))
import run19 as p
from run19 import r, LOG, cuda, setup, replace, infer, metrics
from ablate import _att, verify

original=p.core
past=r.OUT.parent/'run-57167622'


def core(q,k,v,b,dtype,mode,layer,state):
    if mode!='LocalGist':
        return original(q,k,v,b,dtype,mode,layer,state)
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    out=torch.empty((1,4096,1536),device=q.device,dtype=dtype)
    gk=k.reshape(64,64,128).mean(1)
    gv=v.reshape(64,64,192).mean(1)
    gb=b.reshape(8,256,64,4).mean(-1)
    # Center on the query chunk and give the equidistant eighth slot to the left.
    starts=(torch.arange(64,device=q.device)-4).clamp(0,56)
    ids=(starts[:,None]+torch.arange(8,device=q.device)).expand(8,-1,-1).contiguous()
    mask=torch.ones((8,64,64),device=q.device,dtype=torch.uint8).scatter_(-1,ids,0)
    _att[(8,64)](q,k,v,b,ids,gk,gv,gb,mask,out,4096,8,num_warps=4,num_stages=1)
    if state.audit:
        ref=torch.tensor([sorted(sorted(range(64),key=lambda j:abs(j-i))[:8])
                          for i in range(64)],device=q.device)
        assert torch.equal(ids,ref.expand_as(ids))
        assert (mask.sum(-1)==56).all() and not mask.gather(-1,ids).any()
        assert (ids.diff()==1).all() and (ids.size(-1)*64==512)
        # The SSA verifier uses supplied indices and explicitly enumerates the complement.
        state.errors.append(verify(q,k,v,b,out,'SSA',ids))
    return out
def validation(model,samples):
    # Accumulate squared errors over all windows after the full residual block.
    tower = model.ag.tower
    original = tower._forward_block
    layers = []
    def trace(*args,**kwargs):
        result = original(*args,**kwargs)
        layers.append(result[0])
        return result

    pred = {d:[] for d in methods}
    ss = torch.zeros(len(methods),10,device='cuda',dtype=torch.float64)
    ref_ss = torch.zeros_like(ss[0])
    tower._forward_block = trace
    try:
        for i,(a,b,_) in enumerate(samples):
            p.select(i)
            p.state.routes.clear()
            x,z = a.cuda(),b.cuda()
            for j,d in enumerate(methods):
                layers.clear()
                with replace(model,d):
                    prediction = infer(model,x,z)
                assert len(layers)==9 and prediction.shape==(1,6144,64)
                layers.append(prediction)
                pred[d].append(prediction.cpu())
                if not d:
                    ref = [t.float() for t in layers]
                    ref_ss += torch.stack([t.square().sum(dtype=torch.float64) for t in ref])
                else:
                    ss[j] += torch.stack([(t.float()-u).square().sum(dtype=torch.float64)
                                          for t,u in zip(layers,ref)])
    finally:
        del tower._forward_block
    truth = [y.cuda() for _,_,y in samples]
    for j,(d,name) in enumerate(methods.items()):
        a = torch.cat(pred[d]).numpy()
        if d==0:
            np.testing.assert_array_equal(a,np.load(past/"standard.npz")["Fused"])
        else:
            np.save(r.OUT/"LocalGist.npy",a)
        values = metrics([p.cuda() for p in pred[d]],truth)
        r.record('validation',method=name,metrics=values,rel=(ss[j]/ref_ss).sqrt().tolist())



@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert 'L40S' in cuda.get_device_name()
    ds,ids,_=setup()
    assert (past/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(past/'cell_indices.npy'))
    samples=[]
    for i in range(256,320):
        x,rc,y,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None],y[None]))
    del ds
    model=r.frozen()
    assert len(model.ag.tower.blocks)==9
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('setup',gpu=cuda.get_device_name(),torch=torch.__version__,windows=len(samples))
    p.state.rng=torch.Generator(device='cuda')
    p.core=core
    p.methods={6:'LocalGist'}
    p.audit(model,samples[0])
    r.record('checked',layers=9,heads=8,blocks=64,raw=512,gists=56)
    p.methods={0:'Fused',1:'SSA',2:'NoGist',4:'Local',6:'LocalGist'}
    p.benchmark(model,samples)
    p.state.routes.clear()
    global methods
    methods=p.methods={0:'Fused',6:'LocalGist'}
    validation(model,samples)
    p.developmental(model)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
