"""Two DNA-only controls sharing the Pilot 8 cache, readout and training loop."""
import gc
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run as r
from adapter import SSA, readout
from optimizer_p6 import adamw

P8 = r.OUT.parent/'run-56661118'
prior = {(e['event'],e.get('step')):e for e in map(json.loads,(P8/'metrics.jsonl').read_text().splitlines())}
scale = prior['B-SSA',None]['scale']


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(1536,128,bias=False)
        self.out = nn.Linear(128,1536)
        nn.init.zeros_(self.out.bias)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self,h,z):
        blocks = h[0].T.float().reshape(96,64,1536).mean(1)
        change = self.alpha * self.out(F.gelu(self.local(blocks)))
        return change.unsqueeze(0).expand(z.shape[1],-1,-1), None


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        # Construct in Pilot 8 seed order, retaining only shared projections.
        fresh = SSA(film=True)
        self.local, self.key, self.value = fresh.local, fresh.key, fresh.value
        self.out, self.alpha = fresh.out, fresh.alpha

    def forward(self,h,z):
        x = h[0].T.float()
        q = scale * F.normalize(self.local(x.reshape(96,64,1536).mean(1)),dim=-1,eps=1e-6)
        def heads(t):
            return t.view(1,-1,4,16).transpose(1,2)
        a = F.scaled_dot_product_attention(heads(q),heads(self.key(x)),heads(self.value(x)))
        change = self.alpha * self.out(a.transpose(1,2).reshape(1,96,64))
        return change.expand(z.shape[1],-1,-1), None


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def fresh(kind):
    torch.manual_seed(0)
    net = (MLP if kind=='MLP' else Dense)()
    if kind=='Dense':
        init = load(P8/'ssa-0.pt')
        assert all(torch.equal(t,init[k]) for k,t in net.state_dict().items())
    assert sum(p.numel() for p in net.parameters()) == (394753 if kind=='MLP' else 393217)
    return net.cuda()


def train_one(kind,train,cache,baseline):
    train.used.fill(-1)
    net = fresh(kind)
    opt = adamw(net,pilot7=True)
    r.record('init',model=kind,params=sum(p.numel() for p in net.parameters()),
             eps=[g['eps'] for g in opt.param_groups])
    elapsed = peak = 0.
    start = r.now()
    for n in range(1001):
        if n:
            train.epoch,offset = divmod(n-1,32)
            if not offset:
                order = np.random.default_rng((0,train.epoch)).permutation(256)
            torch.cuda.reset_peak_memory_stats()
            t = r.now()
            loss = r.step(net,opt,train,order[offset*8:offset*8+8],check=n==1)
            elapsed += r.now()-t
            peak = max(peak,r.peak())
            if n<=2:
                norms = {k:v.grad.norm().item() for k,v in net.named_parameters()}
                assert norms['alpha']>0 and (n==1 or min(norms.values())>0)
                r.record('gradient_check',model=kind,step=n,norms=norms)
            if n%25==0:
                r.record('train',model=kind,step=n,loss=loss,mean_step_s=elapsed/n)
        if n in r.STEPS:
            train.verify_validation()
            metrics,_ = r.evaluate(cache,net,baseline if n==0 else None)
            if not n:
                assert metrics==baseline and net.alpha.item()==0
            r.record('eval',model=kind,step=n,metrics=metrics,alpha=net.alpha.item())
            torch.save(net.state_dict(),r.OUT/f'{kind}-{n}.pt')
    total = r.now()-start
    np.testing.assert_array_equal(train.used,np.load(P8/'training_cells.npy'))
    assert r.fingerprint(train.model)==prior['sampling',None]['readout_hash']
    r.record('trained',model=kind,training_s=elapsed,with_eval_s=total,peak_gib=peak,
             identical_draws=True,readout_unchanged=True)


def benchmark(kind,model,cache):
    # Use the actual deployed Pilot 8 computation, including its cell-axis expansion.
    if kind=='Frozen':
        net = None
    elif kind=='SSA':
        net = SSA(film=True)
        net.query_scale,net.dna_only = scale,True
        net.load_state_dict(load(P8/'ssa-1000.pt'))
        net.cuda()
    else:
        net = fresh(kind)
        net.load_state_dict(load(r.OUT/f'{kind}-1000.pt'))
    if net is not None:
        net.eval()
        if kind=='SSA':
            metrics,_ = r.evaluate(cache,net)
            assert metrics==prior['ssa',1000]['metrics']
    # Same eight fixed windows per panel, DNA and cell states already on GPU.
    def panel(start):
        return [tuple(cache[i][j].cuda() for j in (0,1,4)) for i in range(start,start+8)]

    def forward(h,z):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            w,b = model.forward_cell_embs_only(z)
            logits = r.batch_conv(h,w.to(h.dtype),b.to(h.dtype))
        if net is None:
            return F.softplus(logits.float()).transpose(1,2)
        return readout(logits,w,net(h,z)[0])

    def timed(fn,warm,reps):
        for i in range(warm):
            fn(i)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for i in range(reps):
            fn(i)
        torch.cuda.synchronize()
        return (time.perf_counter()-start)/reps,r.peak()

    with torch.inference_mode():
        val = panel(256)
        # Verify the frozen readout is equivalent to the logged validation path.
        for i,(h,z,_) in enumerate(val,256):
            torch.testing.assert_close(forward(h,z),cache[i][5].cuda() if net is None else
                readout(cache[i][3].cuda(),cache[i][2].cuda(),net(h,z)[0]),rtol=.005,atol=1e-7)
        del h,z,_
        latency,inf_peak = timed(lambda i:forward(*val[i%8][:2]),32,256)
        del val
    data = dict(model=kind,inference_ms=latency*1000,inference_gib=inf_peak)
    if net is not None:
        net.train()
        batch = panel(0)
        def backward(_):
            net.zero_grad(set_to_none=True)
            for h,z,y in batch:
                (r.loss(forward(h,z),y)/8).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        seconds,train_peak = timed(backward,5,40)
        data.update(batch_s=seconds,windows_s=8/seconds,training_gib=train_peak)
        reference = load(P8/'ssa-1000.pt' if kind=='SSA' else r.OUT/f'{kind}-1000.pt')
        assert all(torch.equal(v.cpu(),reference[k]) for k,v in net.state_dict().items())
    r.record('benchmark',**data)


def main():
    torch.manual_seed(0)
    ds,ids = r.dataset(r.OUT)
    for f in ['windows.tsv','cell_indices.npy']:
        assert (r.OUT/f).read_bytes()==(P8/f).read_bytes()
    r.record('config',gpu=torch.cuda.get_device_name(),seed=0,steps=r.STEPS,scale=scale,
             accumulation=8,cells=64,lr=1e-4,weight_decay=.01,clip=1.,reference=P8.name)
    model = r.frozen()
    original = r.fingerprint(model)
    assert original==prior['frozen_verified',None]['fingerprint']
    cache = []
    train = r.EpochCells(ds,ids,cache,model)
    for i in range(320):
        train.append(i)
        if (i+1)%80==0:
            r.record('cached',windows=i+1)
    assert r.fingerprint(model)==original
    r.record('extraction',peak_gib=r.peak())
    del model.ag
    torch.cuda.empty_cache()
    baseline,_ = r.evaluate(cache)
    assert baseline==prior['baseline',None]['metrics']
    r.record('baseline',metrics=baseline)
    for kind in ['MLP','Dense']:
        train_one(kind,train,cache,baseline)
        gc.collect()
        torch.cuda.empty_cache()
    for kind in ['Frozen','SSA','MLP','Dense']:
        benchmark(kind,model,cache)
        gc.collect()
        torch.cuda.empty_cache()
    assert r.fingerprint(model)==prior['sampling',None]['readout_hash']
    r.record('done',gpu_hours=r.now()/3600)


if __name__=='__main__':
    main()
