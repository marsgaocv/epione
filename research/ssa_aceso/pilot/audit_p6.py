"""Read-only Pilot 6 sensitivity audit. Run via slurm/audit_p6.sbatch."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from adapter import SSA, readout
from diagnose_p2 import metrics
from run import OUT, frozen, fingerprint, dataset, extract

SRC = Path(__file__).resolve().parent / 'run-56634250'


def trace(net, h, z, w, logits):
    x = h[0].T.float().reshape(-1, 64, 1536)
    c = z[0].float()
    query = net.combine(net.local(x.mean(1))[None], net.cell(c)[:, None], c)
    q = query.unflatten(-1, (4, 16)) * .25
    k, v = [proj(x).unflatten(-1, (4, 16)) for proj in (net.key, net.value)]
    pool = net.pool(x).softmax(1).unsqueeze(-1)
    scores = torch.einsum('cbhd,ghd->cbhg', q, (pool*k).sum(1))
    ga = scores.softmax(-1)
    gist = torch.einsum('cbhg,ghd->cbhd', ga, (pool*v).sum(1))
    route = scores.mean(2)
    top = route.topk(4).indices
    raw = torch.einsum('cbhd,cbthd->cbht', q, k[top].flatten(2, 3))
    ra = raw.softmax(-1)
    detail = torch.einsum('cbht,cbthd->cbhd', ra, v[top].flatten(2, 3))
    retrieved = (gist+detail).flatten(2)
    proj = net.out(retrieved)
    update = net.alpha * proj
    delta = torch.einsum('cbd,cd->cb', update, w[0, :, :, 0].float())
    final = logits.float()+delta.repeat_interleave(64, 1)[None]
    pred = F.softplus(final).transpose(1, 2)
    ref, ids = net(h, z)
    assert torch.equal(top, ids) and torch.equal(update, ref)
    assert torch.equal(pred, readout(logits, w, ref))
    return dict(query=query, route=route, gist_attention=ga, gist=gist, detail=detail,
                retrieved=retrieved, projected=proj, gated=update, delta=delta,
                logits=final, predictions=pred), top, ra


def sums(a, b):
    x, y = a.double(), b.double()
    return torch.stack([x.square().sum(), y.square().sum(), (x-y).square().sum(),
                        x.new_tensor(x.numel())])


def summary(total):
    x, y, d, n = total.tolist()
    return dict(original_rms=(x/n)**.5, shuffled_rms=(y/n)**.5, diff_rms=(d/n)**.5,
                relative=(d/x)**.5 if x else None,
                cosine=(x+y-d)/(2*(x*y)**.5) if x*y else None)


def aligned(top, attn):
    # Each absolute token is indexed by its chunk and offset within that chunk.
    idx = top[:, :, None, :, None].expand(-1, -1, 4, -1, 64)
    return attn.new_zeros((*attn.shape[:3], 96, 64)).scatter_(3, idx, attn.unflatten(-1,(4,64)))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    ds, ids = dataset(OUT)
    assert (OUT/'windows.tsv').read_bytes() == (SRC/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids, np.load(SRC/'cell_indices.npy'))
    assert len(ds)==320 and set(ds.intervals.iloc[256:].fold)=={'fold4'}
    rows = [json.loads(s) for s in (SRC/'metrics.jsonl').read_text().splitlines()]
    scale = next(r['scale'] for r in rows if r['event']=='FiLM')
    model = frozen()
    assert fingerprint(model)==next(r['fingerprint'] for r in rows if r['event']=='frozen_verified')
    cache = [tuple(t.cuda() for t in extract(model,ds,ids,i)[:5]) for i in range(256,320)]
    del model, ds
    print('Verified manifests and frozen weights. Validation cache ready.')
    audit(cache, scale, SRC)


@torch.no_grad()
def audit(cache, scale, source, dna_only=False):
    prior = json.loads((source/'diagnosis.json').read_text())
    results = {}
    for step in (0,250,500,1000):
        net = SSA(film=True)
        net.dna_only = dna_only
        net.query_scale = scale
        net.load_state_dict(torch.load(source/f'ssa-{step}.pt',map_location='cpu',weights_only=True))
        net.requires_grad_(False).eval().cuda()
        totals, orig, shuf, jac, exact = {}, [], [], [], []
        for i,(h,z,w,logits,y) in enumerate(cache,256):
            perm = torch.tensor(np.random.default_rng((0,i)).permutation(64), device='cuda')
            a,t,r = trace(net,h,z,w,logits)
            b,u,s = trace(net,h,z[:,perm],w,logits)
            orig.append(a['predictions'])
            shuf.append(b['predictions'])
            ma,mb = [r.new_zeros((*p.shape[:2],96)).scatter_(2,p,1) for p in (t,u)]
            overlap = (ma*mb).sum(-1).double()
            jac.append((overlap/(8-overlap)).mean())
            exact.append((overlap==4).double().mean())
            a['top4'],b['top4'] = ma,mb
            for key in a:
                totals[key] = totals.get(key,0)+sums(a[key],b[key])
            for j in range(0,64,8):
                sl = slice(j,j+8)
                stats = sums(aligned(t[sl],r[sl]),aligned(u[sl],s[sl]))
                totals['token_attention'] = totals.get('token_attention',0)+stats
        truth = [item[4] for item in cache]
        base, shift = metrics(orig,truth),metrics(shuf,truth)
        error = max(abs(value-prior[str(step)][kind][k]) for kind,row in
                    [('original',base),('shuffled',shift)] for k,value in row.items())
        assert error < 1e-7
        if not step:
            assert all(torch.equal(x,y) for x,y in zip(orig,shuf))
        results[step] = dict(stages={k:summary(v) for k,v in totals.items()},
            gate=net.alpha.item(), jaccard=torch.stack(jac).mean().item(),
            identical_sets=torch.stack(exact).mean().item(), original=base, shuffled=shift,
            delta={k:shift[k]-base[k] for k in base}, max_replay_error=error)
        if dna_only:
            assert results[step]['jaccard'] == 1. and base == shift
            assert all(stage['diff_rms']==0 for stage in results[step]['stages'].values())
        print(step, 'max replay error', error)
        (OUT/'audit.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
