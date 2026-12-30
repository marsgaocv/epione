"""Evaluation only. Invoke from slurm with an unused output path as argv[1]."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from adapter import SSA, readout, jaccard
from run import OUT, frozen, fingerprint, dataset, extract, loss

P2 = Path(__file__).resolve().parent / 'run-56574081'


def cosine(q):
    # Mean over distinct cell slots, then over query blocks.
    unit = F.normalize(q.double(), dim=-1)
    return (unit.sum(0).square().sum(-1) - unit.square().sum((0,-1))).mean() / (64*63)


def match(a, b):
    n = (a.unsqueeze(-1) == b.unsqueeze(-2)).sum((-1,-2))
    return (n / (8-n)).mean()


def diagnose(net, h, z, top):
    x = h[0].T.float().reshape(96,64,1536)
    d = net.local(x.mean(1))[None]
    c = net.cell(z[0].float())[:,None]
    k = net.key(x).unflatten(-1,(4,16))
    gist = (net.pool(x).softmax(1).unsqueeze(-1)*k).sum(1)

    def score(q):
        heads = q.unflatten(-1,(4,16)) * .25
        return torch.einsum('cbhd,ghd->cbhg', heads, gist).mean(2)

    combined = net.combine(d, c, z[0].float())
    raw_d, raw_c = d, c
    if net.query_scale is not None:
        d = net.query_scale * F.normalize(d, dim=-1, eps=1e-6)
        c = net.query_scale * F.normalize(c, dim=-1, eps=1e-6)
    if net.dna_only:
        assert torch.equal(combined, d.expand_as(combined))
        both = score(combined)
        v = both.topk(5).values
        assert torch.equal(both.topk(4).indices,top) and torch.equal(top,top[:1].expand_as(top))
        assert torch.equal(both,both[:1].expand_as(both))
        sd = both.std(-1,unbiased=False).mean()
        zero = sd.new_zeros(())
        return dict(token=x.norm(dim=-1).mean(), block=x.mean(1).norm(dim=-1).mean(),
                    z=z.float().norm(dim=-1).mean(), qdna=d.norm(dim=-1).mean(),
                    pre_dna=raw_d.norm(dim=-1).mean(), cos_combined=cosine(combined),
                    sd_dna=sd, sd_total=sd, sd_cell=zero, sd_cell_total=zero,
                    sd_interaction=zero, sd_across_cells=zero, sd_centered=zero,
                    margin=(v[...,3]-v[...,4]).mean(), pair_sd=zero, reversal=zero,
                    original=jaccard(top), dna=jaccard(top), dna_match=match(top,top))
    dna, cell, both = map(score, (d,c,combined))
    # FiLM adds a DNA-by-cell interaction, absent from either isolated term.
    interaction = score(d * net.gamma(z[0].float())[:,None]) if net.gamma is not None else 0
    torch.testing.assert_close(dna+cell+interaction, both, atol=2e-5, rtol=2e-5)
    assert torch.equal(both.topk(4).indices, top)
    dt, ct = [s.topk(4).indices.expand_as(top) for s in (dna,cell)]
    values, idx = both.topk(5)
    margin = values[...,3] - values[...,4]
    # Candidate pair fixed by reference cell and block. Compare every other cell.
    blocks = torch.arange(96,device=h.device)[None,:]
    diff = both[:,blocks,idx[...,3]] - both[:,blocks,idx[...,4]]
    assert diff.shape == (64,64,96)
    torch.testing.assert_close(diff.diagonal(dim1=0,dim2=1).T,margin)
    std = lambda t,axis: t.std(axis,unbiased=False).mean()
    extra = {}
    if net.gamma is not None:
        cell = cell + interaction
        extra = dict(sd_interaction=std(interaction,-1), sd_cell_total=std(cell,-1))
    return dict(**extra, token=x.norm(dim=-1).mean(), block=x.mean(1).norm(dim=-1).mean(),
                z=z.float().norm(dim=-1).mean(), qdna=d.norm(dim=-1).mean(),
                qcell=c.norm(dim=-1).mean(), pre_dna=raw_d.norm(dim=-1).mean(), pre_cell=raw_c.norm(dim=-1).mean(),
                cos_combined=cosine(combined), cos_cell=cosine(c),
                sd_dna=std(dna,-1), sd_cell=std(score(c),-1), sd_total=std(both,-1),
                sd_across_cells=std(cell,0), sd_centered=std(cell-cell.mean(-1,keepdim=True),0),
                margin=margin.mean(), pair_sd=std(diff,0),
                reversal=(diff<0).sum()/(64*63*96),
                original=jaccard(top), dna=jaccard(dt), cell=jaccard(ct),
                dna_match=match(top,dt), cell_match=match(top,ct))


def metrics(pred, truth):
    spec, losses = [], []
    for p,y in zip(pred,truth):
        losses.append(loss(p,y))
        a,b = [t[0].reshape(-1,32,64).sum(1).log1p() for t in (p,y)]
        a,b = a-a.mean(1,keepdim=True),b-b.mean(1,keepdim=True)
        keep = b.abs().sum(1)>0
        r = (a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-8)
        spec.append(r[keep].mean() if keep.any() else p.new_zeros(()))
    a,b = [np.log1p(np.concatenate([t[0].cpu().numpy() for t in group])) for group in (pred,truth)]
    return dict(val_loss=torch.stack(losses).mean().item(),
                val_pearson_log=float(pearsonr(a.ravel(),b.ravel())[0]),
                val_pearson_per_cell=float(np.nanmean([pearsonr(x,y)[0] for x,y in zip(a.T,b.T)])),
                val_spec_r=torch.stack(spec).mean().item())


@torch.no_grad()
def main():
    torch.manual_seed(0)
    ds,ids = dataset(OUT)
    assert (OUT/'windows.tsv').read_bytes()==(P2/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(P2/'cell_indices.npy'))
    assert set(ds.intervals.iloc[256:].fold)=={'fold4'} and len(ds)==320
    rows = [json.loads(s) for s in (P2/'metrics.jsonl').read_text().splitlines()]
    logs = {r['step']:r for r in rows if r['event']=='ssa'}
    model = frozen()
    assert fingerprint(model)==next(r['fingerprint'] for r in rows if r['event']=='frozen_verified')
    cache = [tuple(t.cuda() for t in extract(model,ds,ids,i)[:5]) for i in range(256,320)]
    del model, ds
    evaluate_checkpoints(cache, logs, P2, None)


@torch.no_grad()
def evaluate_checkpoints(cache, logs, source, scale, film=False, dna_only=False):
    perms = [torch.tensor(np.random.default_rng((0,i)).permutation(64), device='cuda')
             for i in range(256,320)]
    print('Verified validation manifests and backbone. Cached 64 windows.')
    truth = [item[4] for item in cache]
    results = {}
    for step in (0,250,500,1000):
        net = SSA(film=film)
        net.dna_only = dna_only
        net.query_scale = scale
        net.load_state_dict(torch.load(source/f'ssa-{step}.pt',map_location='cpu',weights_only=True))
        net.requires_grad_(False).eval().cuda()
        stats, original, shuffled = [], [], []
        for (h,z,w,logits,y),perm in zip(cache,perms):
            update,top = net(h,z)
            stats.append(diagnose(net,h,z,top))
            original.append(readout(logits,w,update))
            shuffled.append(readout(logits,w,net(h,z[:,perm])[0]))
            if step==0:
                assert torch.equal(original[-1],shuffled[-1])
        avg = {k:torch.stack([v[k] for v in stats]).double().mean().item() for k in stats[0]}
        if not dna_only:
            avg['ratio'] = avg['qdna']/avg['qcell']
        base,shift = metrics(original,truth),metrics(shuffled,truth)
        delta = {k:shift[k]-base[k] for k in base}
        errors = {k:base[k]-logs[step]['metrics'][k] for k in base}
        assert max(map(abs,errors.values())) < 1e-7 and abs(avg['original']-logs[step]['jaccard'])<2e-7
        results[step] = dict(stats=avg,original=base,shuffled=shift,delta=delta,replay_errors=errors)
        print(step,json.dumps(results[step],allow_nan=False))
        (OUT/'diagnosis.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
