"""Train a new P11-C adapter on the frozen step-1000 P13-A decoder."""
import json
import torch
import numpy as np
from pilot13.train import (SRC, setup, r, LOG, ev, cache_panel, forward, metrics, jaccard,
                           PositionSSA, variation, adamw, within_kl)
from pilot11b.train import developmental

READOUT = r.OUT.parent/'run-57086898/A'


@torch.no_grad()
def evaluate(model,net,cache,n,fingerprint):
    assert r.fingerprint(model)==fingerprint
    net.eval()
    losses,preds,truth,overlap=[],[],[],[]
    spatial=[None]*256
    for i,item in enumerate(cache):
        h,z,y=(v.cuda() for v in item)
        p,top,w=forward(model,net,h,z)
        if n==0:
            base=forward(model,None,h,z)[0]
            assert torch.equal(p,base), (i,(p-base).abs().max().item())
        if i<256:
            losses.append(r.loss(p,y))
        else:
            preds.append(p)
            truth.append(y)
            overlap.append(jaccard(top))
            spatial.append((h,z,w))
    m=metrics(preds,truth)
    m['train_loss']=torch.stack(losses).mean().item()
    jac=torch.stack(overlap).mean().item()
    if n==0:
        ref=next(e['metrics'] for e in map(json.loads,(READOUT/'metrics.jsonl').read_text().splitlines())
                 if e['event']=='eval' and e['step']==1000)
        error=max(abs(m[k]-v) for k,v in ref.items())
        assert error<1e-7 and jac==LOG['ssa',0]['jaccard']
        r.record('replay',exact_windows=len(cache),max_metric_error=error)
    r.record('eval',step=n,metrics=m,alpha=net.alpha.item(),jaccard=jac,fingerprint=fingerprint)
    variation(net,spatial,n)
    torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')


def fit(model,cache,targets,emb,cells,which,fingerprint):
    torch.manual_seed(0)
    net=PositionSSA().cuda()
    ref=ev.load(SRC/'ssa-0.pt')
    assert ref.keys()==net.state_dict().keys()
    assert all(torch.equal(p.cpu(),ref[k]) for k,p in net.state_dict().items())
    ssa=adamw(net,pilot7=True)
    assert {p for g in ssa.param_groups for p in g['params']}==set(net.parameters())
    assert all(p.requires_grad for p in net.parameters())
    r.record('config',params=sum(p.numel() for p in net.parameters()),readout=str(READOUT/'readout-1000.pt'),
             steps=1000,seed=0,scale=net.query_scale,gpu=torch.cuda.get_device_name())
    half=torch.arange(64,device='cuda')//32
    evaluate(model,net,cache,0,fingerprint)
    frozen=list(model.parameters())
    versions=tuple(p._version for p in frozen)
    torch.cuda.reset_peak_memory_stats()
    elapsed=peak=0.
    used=np.zeros_like(which,dtype=bool)
    for n in range(1,1001):
        epoch,offset=divmod(n-1,32)
        if offset==0:
            order=np.random.default_rng((0,epoch)).permutation(256)
        t=r.now()
        net.train()
        ssa.zero_grad(set_to_none=True)
        values=torch.zeros(3,device='cuda')
        num=0
        for i in order[offset*8:offset*8+8]:
            idx=cells[epoch,i]
            assert not used[epoch,i] and idx.min()>=0
            used[epoch,i]=True
            h=cache[i][0].cuda()
            z=torch.from_numpy(emb[idx])[None].cuda()
            y=torch.from_numpy(targets[i][idx].toarray().T.copy())[None].cuda()
            p,_,_=forward(model,net,h,z)
            pred,target=p.float().clone(),y.float().clone()
            main=r.poisson_multinomial_torch(pred,target,total_weight=.2)/8
            extra=main.new_zeros(())
            if which[epoch,i]>=0:
                raw=within_kl(pred,target,half,32)
                extra=(main.detach()/raw.detach().clamp_min(1e-6))*raw
                values[2]+=raw.detach()
                num+=1
            (main+extra).backward()
            values[0]+=main.detach()
            values[1]+=extra.detach()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if n==1:
            assert net.alpha.grad.abs()>0
        if n==2:
            assert all(p.grad.norm()>0 for p in net.parameters())
        ssa.step()
        a,b,k=values.tolist()
        elapsed+=r.now()-t
        peak=max(peak,r.peak())
        assert tuple(p._version for p in frozen)==versions
        r.record('train',step=n,atac=a,stage=b,total=a+b,paired=num,raw_kl=k/num if num else None,
                 mean_step_s=elapsed/n,grad=grad.item())
        if n in r.STEPS:
            evaluate(model,net,cache,n,fingerprint)
            torch.cuda.reset_peak_memory_stats()
    assert np.array_equal(used,cells[:,:,0]>=0) and used.sum()==8000
    r.record('trained',train_seconds=elapsed,peak=peak,paired=int((which>=0).sum()),draws=int(used.sum()))
    return net.eval().requires_grad_(False)


if __name__=='__main__':
    torch.manual_seed(0)
    ds,ids,_=setup()
    for source in (READOUT.parent,SRC):
        assert (r.OUT/'windows.tsv').read_bytes()==(source/'windows.tsv').read_bytes()
        np.testing.assert_array_equal(ids,np.load(source/'cell_indices.npy'))
    with np.load(SRC/'sampling.npz') as ref:
        cells,which=ref['cells'],ref['triples']
    assert (which>=0).sum()==3990
    model=r.frozen()
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    state=ev.load(READOUT/'readout-1000.pt')
    model.cell_state_to_conv.load_state_dict(state,strict=True)
    assert all(torch.equal(v.cpu(),state[k]) for k,v in model.cell_state_to_conv.state_dict().items())
    fingerprint=r.fingerprint(model)
    assert fingerprint!=LOG['frozen_verified',None]['fingerprint']
    cache,targets=cache_panel(model,ds,ids)
    net=fit(model,cache,targets,ds.embedding,cells,which,fingerprint)
    del cache,targets,ds
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    developmental(model,net)
    path=r.OUT/'fc.tsv'
    path.write_text(path.read_text().replace('P11B','P14',1))
    assert r.fingerprint(model)==fingerprint
    r.record('verified',frozen=True,fingerprint=fingerprint)
