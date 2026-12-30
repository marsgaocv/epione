"""P11-B with P11-A stage sampling and objective."""
import numpy as np
import torch
from pilot11a.train import StageCells, within_kl, setup, r, LOG, ev, adamw
from pilot11b.train import PositionSSA, correction, prediction, evaluate, variation, developmental


def train(model,ds,ids,triples):
    cache = []
    train = StageCells(ds,ids,cache,model)
    train.prepare(triples)
    for i in range(320):
        train.append(i)
        if (i+1)%80==0:
            r.record('cache',windows=i+1)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    frozen,_ = r.evaluate(cache)
    assert frozen==LOG['baseline',None]['metrics']
    r.record('frozen',metrics=frozen)
    old = ev.load(r.OUT.parent/'run-57072462'/'ssa-0.pt')
    torch.manual_seed(0)
    net = PositionSSA().cuda()
    r.record('config',params=sum(p.numel() for p in net.parameters()),seed=0,
             loss='ATAC+stage',scale=net.query_scale,gpu=torch.cuda.get_device_name())
    assert old.keys()==net.state_dict().keys()
    assert all(torch.equal(p.cpu(),old[k]) for k,p in net.state_dict().items())
    opt = adamw(net,pilot7=True)
    half = torch.arange(64,device='cuda')//32
    start = r.now()
    elapsed = 0.
    for n in range(1001):
        if n:
            train.epoch,offset = divmod(n-1,32)
            if not offset:
                order = np.random.default_rng((0,train.epoch)).permutation(256)
            t = r.now()
            net.train()
            opt.zero_grad(set_to_none=True)
            num = 0
            values = torch.zeros(3,device='cuda')
            for i in order[8*offset:8*offset+8]:
                (h,z,w,logits,y,base),paired = train[i]
                delta,_ = correction(net,h,z,w)
                p = prediction(logits,delta)
                if n==1:
                    torch.testing.assert_close(p,base,rtol=.005,atol=1e-7)
                # Reference ATAC function adds 1e-6 in-place. Use local copies
                # for the exact reference order, without altering cached targets.
                pred,target = p.float().clone(),y.float().clone()
                main = r.poisson_multinomial_torch(pred,target,total_weight=.2)/8
                extra = main.new_zeros(())
                if paired:
                    raw = within_kl(pred,target,half,32)
                    extra = (main.detach()/raw.detach().clamp_min(1e-6))*raw
                    values[2] += raw.detach()
                    num += 1
                (main+extra).backward()
                values[0] += main.detach()
                values[1] += extra.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if n<=2:
                assert net.alpha.grad.abs()>0
                if n==2:
                    assert all(p.grad.norm()>0 for p in net.parameters())
            opt.step()
            a,b,k = values.tolist()
            elapsed += r.now()-t
            r.record('train',step=n,atac=a,stage=b,total=a+b,paired=num,
                     raw_kl=k/num if num else None,mean_step_s=elapsed/n)
        if n in r.STEPS:
            train.verify_validation()
            metrics,jac = evaluate(cache,net,frozen if not n else None)
            if not n:
                assert metrics==LOG['ssa',0]['metrics'] and jac==LOG['ssa',0]['jaccard']
            r.record('eval',step=n,metrics=metrics,jaccard=jac,alpha=net.alpha.item())
            torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')
            variation(net,cache,n)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    np.testing.assert_array_equal(train.used[:,:,0]>=0,train.reference[:,:,0]>=0)
    with np.load(r.OUT.parent/'run-57066175/sampling.npz') as reference:
        np.testing.assert_array_equal(train.used,reference['cells'])
        np.testing.assert_array_equal(train.which,reference['triples'])
    np.savez(r.OUT/'sampling.npz',cells=train.used,triples=train.which)
    r.record('trained',paired=int((train.which>=0).sum()),triple_count=len(set(train.which[train.which>=0])),
             train_seconds=elapsed,with_eval=r.now()-start,peak=r.peak())
    return net.eval().requires_grad_(False),cache


if __name__=='__main__':
    torch.manual_seed(0)
    ds,ids,triples=setup()
    model=r.frozen()
    net,cache=train(model,ds,ids,triples)
    del cache,ds
    torch.cuda.empty_cache()
    developmental(model,net)
    path=r.OUT/'fc.tsv'
    path.write_text(path.read_text().replace('P11B','P11C',1))
