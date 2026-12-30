"""Only missing evaluations. P19 sliding Local, P22 block LocalGist, P18 SSA."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot19'))
import run19 as p
from run19 import r, LOG, cuda, setup, replace, infer, metrics
from windows23 import _att, _raw, verify, fused

past=r.OUT.parent/'run-57167622'
old=r.OUT.parent/'run-57150432'
missing={k+j:f'{method}_{k}' for j,method in [(0,'Local'),(64,'LocalGist')] for k in (4,16,32)}
ssa={128+k:f'SSA_{k}' for k in (4,16,32)}


def core(q,k,v,b,dtype,mode,layer,state):
    if mode=='Fused':
        return fused(q,k,v,b,dtype,64)
    family,count=mode.split('_')
    keep=int(count)
    if family=='SSA':
        return fused(q,k,v,b,dtype,keep)
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    out=torch.empty((1,4096,1536),device=q.device,dtype=dtype)
    if family=='Local':
        _raw[(8,64)](q,k,v,b,None,out,1,keep,num_warps=4,num_stages=1)
        if state.audit:
            state.errors.append(verify(q,k,v,b,out,'Local',None,keep))
    else:
        assert family=='LocalGist'
        gk=k.reshape(64,64,128).mean(1)
        gv=v.reshape(64,64,192).mean(1)
        gb=b.reshape(8,256,64,4).mean(-1)
        starts=(torch.arange(64,device=q.device)-keep//2).clamp(0,64-keep)
        ids=(starts[:,None]+torch.arange(keep,device=q.device)).expand(8,-1,-1).contiguous()
        mask=torch.ones((8,64,64),device=q.device,dtype=torch.uint8).scatter_(-1,ids,0)
        _att[(8,64)](q,k,v,b,ids,gk,gv,gb,mask,out,4096,keep,num_warps=4,num_stages=1)
        if state.audit:
            ref=torch.tensor([sorted(sorted(range(64),key=lambda j:abs(j-i))[:keep])
                              for i in range(64)],device=q.device)
            assert torch.equal(ids,ref.expand_as(ids))
            assert (mask.sum(-1)==64-keep).all() and not mask.gather(-1,ids).any()
            state.errors.append(verify(q,k,v,b,out,'SSA',ids,keep))
    return out


def standard(model,samples):
    prior={e['method']:e['metrics'] for e in map(json.loads,(old/'metrics.jsonl').read_text().splitlines())
           if e['event']=='validation'}
    truth=[y.cuda() for _,_,y in samples]
    ref=np.load(past/'standard.npz')['Fused'].astype(float)
    for d,name in p.methods.items():
        with replace(model,d):
            preds=[infer(model,x.cuda(),z.cuda()) for x,z,_ in samples]
        vals=metrics(preds,truth)
        arr=torch.cat(preds).cpu().numpy()
        np.save(r.OUT/(name+'.npy'),arr)
        if d in ssa:
            assert vals==prior['SSA'+format(100*(d-128)/64,'g')],(name,vals)
        err=np.sqrt(np.sum((arr-ref)**2)/np.sum(ref**2))
        r.record('validation',method=name,metrics=vals,error=err)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    assert 'L40S' in cuda.get_device_name()
    ds,ids,_=setup()
    for folder in (past,old,r.OUT.parent/'run-57177611'):
        assert (folder/'windows.tsv').read_bytes()==(r.OUT/'windows.tsv').read_bytes()
        np.testing.assert_array_equal(ids,np.load(folder/'cell_indices.npy'))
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
    p.methods=missing
    p.audit(model,samples[0])
    p.methods={0:'Fused',**missing}
    p.benchmark(model,samples)
    p.methods={**missing,**ssa}
    standard(model,samples)
    p.methods={0:'Fused',**missing}
    p.developmental(model)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('verified',unchanged=True)


if __name__=='__main__':
    main()
