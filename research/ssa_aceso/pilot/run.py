"""Single GPU, one frozen checkpoint, one adapter. Run through frozen_pilot.sbatch."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr
from scooby.utils.utils import poisson_multinomial_torch
from epione.models import aceso
from epione.models.aceso._alphagenome import batch_conv
from adapter import SSA, jaccard, readout
from data import dataset, SHA

START = int(os.environ['PILOT_START'])
OUT = Path(sys.argv[1])
OUT.mkdir()
STEPS = (0, 100, 250, 500, 1000)
CK = Path(os.environ['ACESO_WEIGHTS']) / 'aceso_sparse/decoder_ag_scooby_ft160k_mixed.best.pt'


def now():
    torch.cuda.synchronize()
    return time.time() - START


def peak():
    return torch.cuda.max_memory_allocated() / 2**30


def record(event, **values):
    line = json.dumps(dict(event=event, seconds=now(), **values), allow_nan=False)
    print(line, flush=True)
    with (OUT / 'metrics.jsonl').open('a') as log:
        print(line, file=log)


def frozen():
    file = hf_hub_download(os.environ['AG_REPO'], 'model_all_folds.safetensors',
                           revision=os.environ['AG_REVISION'])
    model = aceso.build_decoder(512, device='cuda', backbone='alphagenome', checkpoint=file)
    ck = torch.load(CK, map_location='cpu', weights_only=False)
    assert ck['step'] == 14500 and len(ck['model']) == 156
    assert set(ck['model']) == {n for n, p in model.named_parameters() if p.requires_grad}
    assert not model.load_state_dict(ck['model'], strict=False).unexpected_keys
    return model.requires_grad_(False).eval()


def fingerprint(model):
    assert not any(m.training for m in model.modules())
    sha = hashlib.sha256()
    for p in model.parameters():
        assert not p.requires_grad and p.grad is None
        sha.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return sha.hexdigest()


def loss(p, y):
    # Upstream implementation adds epsilon in place to both arguments.
    return poisson_multinomial_torch(p.float().clone(), y.clone(), total_weight=0.2)


@torch.no_grad()
def extract(model, ds, ids, i):
    x, rc, y, z = ds[i]
    assert not rc and np.array_equal(z.numpy(), ds.embedding[ids[i]])
    x, z, y = x.T[None].cuda(), z[None].cuda(), y[None].cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = model.forward_seq_to_emb(x)
        w, b = model.forward_cell_embs_only(z)
        base = model.forward_convs_on_emb(h, w, b).float()
        logits = batch_conv(h, w.to(h.dtype), b.to(h.dtype))
        if i == 0:
            torch.testing.assert_close(base, model(x, z).float())
    assert h.shape == (1, 1536, 6144) and base.shape == y.shape == (1, 6144, 64)
    return tuple(t.cpu() for t in (h, z, w, logits, y, base))


def initialize():
    torch.manual_seed(0)
    net = SSA().cuda()
    return net, torch.optim.AdamW(net.parameters(), lr=1e-4)


def step(net, opt, cache, indices, check=False):
    net.train()
    opt.zero_grad(set_to_none=True)
    total = 0
    for i in indices:
        h, z, w, logits, y, base = (t.cuda() for t in cache[i])
        u, _ = net(h, z)
        p = readout(logits, w, u)
        value = loss(p, y)
        if check:
            torch.testing.assert_close(p, base, rtol=0.005, atol=1e-7)
            torch.testing.assert_close(value, loss(base, y), rtol=0.001, atol=1e-7)
        (value / 8).backward()
        total += value.detach() / 8
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return total.item()


@torch.no_grad()
def evaluate(cache, net=None, baseline=None):
    if net is not None:
        net.eval()
    losses, spec, overlap, pred, truth = [], [], [], [], []
    for i, item in enumerate(cache):
        h, z, w, logits, y, base = (t.cuda() for t in item)
        p = base
        if net is not None:
            update, top = net(h, z)
            p = readout(logits, w, update)
            if baseline is not None:
                torch.testing.assert_close(p, base, rtol=0.005, atol=1e-7)
            if i >= 256:
                overlap.append(jaccard(top))
        losses.append(loss(p, y))
        if i < 256:
            continue
        pred.append(p[0].cpu().numpy())
        truth.append(y[0].cpu().numpy())
        a, b = [t[0].reshape(-1, 32, 64).sum(1).log1p() for t in (p, y)]
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        keep = b.abs().sum(1) > 0
        r = (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1) + 1e-8)
        spec.append(r[keep].mean() if keep.any() else p.new_zeros(()))
    a, b = [np.log1p(np.concatenate(x)) for x in (pred, truth)]
    metrics = dict(train_loss=torch.stack(losses[:256]).mean().item(),
                   val_loss=torch.stack(losses[256:]).mean().item(),
                   val_pearson_log=float(pearsonr(a.ravel(), b.ravel())[0]),
                   val_pearson_per_cell=float(np.nanmean([pearsonr(x,y)[0] for x,y in zip(a.T,b.T)])),
                   val_spec_r=torch.stack(spec).mean().item())
    return metrics, torch.stack(overlap).mean().item() if overlap else None


def main():
    torch.manual_seed(0)
    record('config', checkpoint=str(CK), bed_sha256=SHA, seed=0, steps=STEPS,
           windows=[256,64], cells=64, accum=8, lr=1e-4, chunk=64, block=64,
           heads=4, hidden=64, top_k=4, rc=False, shift=0, gpu=torch.cuda.get_device_name())
    ds, ids = dataset(OUT)
    model = frozen()
    original = fingerprint(model)
    cache = []
    t = now()
    for i in range(8):
        cache.append(extract(model, ds, ids, i))
    extract_sec = (now()-t)/8
    shared_peak = peak()
    torch.cuda.reset_peak_memory_stats()
    net, opt = initialize()
    count = sum(p.numel() for p in net.parameters())
    assert all(p.requires_grad for p in net.parameters())
    t = now()
    for n in range(2):
        value = step(net, opt, cache, range(8), check=n == 0)
        norms = {k:p.grad.norm().item() for k,p in net.named_parameters()}
        assert norms['alpha'] > 0 and net.alpha.item() != 0
        if n:
            assert min(norms.values()) > 0
        record('smoke', step=n+1, loss=value, gradients=norms, alpha=net.alpha.item())
    seconds = (now()-t)/2
    assert fingerprint(model) == original
    # Allow a full training microbatch per evaluation window plus CPU metrics.
    estimate = now() + 1.25*(312*extract_sec + (1000+6*320/8)*seconds + 300)
    record('cost', step_s=seconds, extract_s=extract_sec, projected_gpu_hours=estimate/3600,
           smoke_peak_gib=peak(), extraction_peak_gib=shared_peak, trainable=count)
    if estimate > 8*3600:
        raise SystemExit('Projected budget exceeded')
    del net, opt
    for i in range(8,320):
        cache.append(extract(model, ds, ids, i))
        if len(cache)%40 == 0:
            record('cached', windows=len(cache))
    assert fingerprint(model) == original
    shared_peak = max(shared_peak, peak())
    record('frozen_verified', fingerprint=original, shared_peak_gib=shared_peak)
    # All further steps use detached outputs. Frozen weights cannot be mutated.
    del model, ds
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = now()
    base, _ = evaluate(cache)
    record('baseline', metrics=base, trainable=0, eval_s=now()-t, peak_gib=peak())
    torch.cuda.reset_peak_memory_stats()
    net, opt = initialize()
    elapsed = 0.
    for n in range(1001):
        if now() > 28500:
            raise SystemExit('Budget guard')
        if n:
            offset = ((n-1)*8)%256
            if not offset:
                order = np.random.default_rng((0,(n-1)//32)).permutation(256)
            t = now()
            value = step(net, opt, cache, order[offset:offset+8])
            elapsed += now()-t
            if n%25 == 0:
                record('train', step=n, loss=value, mean_step_s=elapsed/n)
        if n in STEPS:
            t = now()
            metrics, overlap = evaluate(cache, net, base if n == 0 else None)
            delta = {k:(v-base[k])*(-1 if k.endswith('loss') else 1) for k,v in metrics.items()}
            pct = {k:100*v/abs(base[k]) if base[k] else None for k,v in delta.items()}
            record('ssa', step=n, metrics=metrics, gain=delta, gain_pct=pct, alpha=net.alpha.item(),
                   jaccard=overlap, trainable=count, peak_gib=peak(), eval_s=now()-t,
                   mean_step_s=elapsed/n if n else None)
            torch.save(net.state_dict(), OUT / f'ssa-{n}.pt')
    record('done', gpu_hours=now()/3600, peak_gib=max(shared_peak,peak()))


if __name__ == '__main__':
    main()
