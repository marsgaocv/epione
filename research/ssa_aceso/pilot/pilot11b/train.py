"""Pilot 11-B: P7 with a four-output local linear modulator."""
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.stats import pearsonr
from pilot11a.train import r, P7, LOG, ev, setup, heads
from adapter import SSA, jaccard
from optimizer_p6 import adamw


class PositionSSA(SSA):
    def __init__(self):
        super().__init__(film=True)
        self.query_scale = LOG['FiLM',None]['scale']
        self.modulator = torch.nn.Linear(1536,4)
        torch.nn.init.zeros_(self.modulator.weight)
        torch.nn.init.zeros_(self.modulator.bias)

    def factors(self,h):
        return 1+self.modulator(h[0].T.float().reshape(96,64,1536)).tanh()


def correction(net,h,z,w):
    update,top = net(h,z)
    # Each factor scales 384 contiguous channels. Contract those channels
    # against the frozen readout first, avoiding a cell x bin x 1536 copy.
    terms = (update*w[0,:,None,:,0].float()).reshape(len(update),96,4,384).sum(-1)
    delta = torch.einsum('cbg,btg->cbt',terms,net.factors(h))
    return delta,top


def prediction(logits,delta):
    return F.softplus(logits.float()+delta.flatten(1)[None]).transpose(1,2)


@torch.no_grad()
def variation(net,cache,n):
    stats=[]
    for i,(h,z,w,*_) in enumerate(cache[256:]):
        h,z,w=h.cuda(),z.cuda(),w.cuda()
        d,_=correction(net,h,z,w)
        if i==0:
            u,_=net(h,z)
            explicit=u[:2,:,None,:]*net.factors(h).repeat_interleave(384,-1)[None]
            ref=(explicit*w[0,:2,None,None,:,0].float()).sum(-1)
            torch.testing.assert_close(ref,d[:2],atol=1e-5,rtol=1e-4)
        sd=d.std(-1,unbiased=False)
        stats.append(torch.stack([sd.square().mean(),d.square().mean(),(sd>0).float().mean(),
                                  (d.amax(-1)-d.amin(-1)).mean()]))
    var,total,fraction,span=torch.stack(stats).mean(0).tolist()
    r.record('variation',step=n,within_rms=var**.5,total_rms=total**.5,fraction=fraction,mean_range=span)


@torch.no_grad()
def evaluate(cache, net=None, baseline=None):
    if net is not None:
        net.eval()
    losses, spec, overlap, pred, truth = [], [], [], [], []
    for i, item in enumerate(cache):
        h, z, w, logits, y, base = (t.cuda() for t in item)
        p = base
        if net is not None:
            delta, top = correction(net,h,z,w)
            p = prediction(logits,delta)
            if baseline is not None:
                torch.testing.assert_close(p, base, rtol=0.005, atol=1e-7)
            if i >= 256 and top is not None:
                overlap.append(jaccard(top))
        losses.append(r.loss(p, y))
        if i < 256:
            continue
        pred.append(p[0].cpu().numpy())
        truth.append(y[0].cpu().numpy())
        a, b = [t[0].reshape(-1, 32, 64).sum(1).log1p() for t in (p, y)]
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        keep = b.abs().sum(1) > 0
        corr = (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1) + 1e-8)
        spec.append(corr[keep].mean() if keep.any() else p.new_zeros(()))
    a, b = [np.log1p(np.concatenate(x)) for x in (pred, truth)]
    metrics = dict(train_loss=torch.stack(losses[:256]).mean().item(),
                   val_loss=torch.stack(losses[256:]).mean().item(),
                   val_pearson_log=float(pearsonr(a.ravel(), b.ravel())[0]),
                   val_pearson_per_cell=float(np.nanmean([pearsonr(x,y)[0] for x,y in zip(a.T,b.T)])),
                   val_spec_r=torch.stack(spec).mean().item())
    return metrics, torch.stack(overlap).mean().item() if overlap else None



def train(model,ds,ids):
    cache=[]
    train=r.EpochCells(ds,ids,cache,model)
    for i in range(320):
        train.append(i)
        if (i+1)%80==0:
            r.record('cache',windows=i+1)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    frozen,_=r.evaluate(cache)
    assert frozen==LOG['baseline',None]['metrics']
    old=ev.load(P7/'ssa-0.pt')
    torch.manual_seed(0)
    net=PositionSSA().cuda()
    assert all(torch.equal(net.state_dict()[k].cpu(),v) for k,v in old.items())
    assert not any(p.count_nonzero() for p in net.modulator.parameters())
    opt=adamw(net,pilot7=True)
    r.record('config',params=sum(p.numel() for p in net.parameters()),seed=0,
             loss='ATAC',scale=net.query_scale,gpu=torch.cuda.get_device_name())
    elapsed=0.
    start=r.now()
    for n in range(1001):
        if n:
            train.epoch,offset=divmod(n-1,32)
            if not offset:
                order=np.random.default_rng((0,train.epoch)).permutation(256)
            t=r.now()
            net.train()
            opt.zero_grad(set_to_none=True)
            total=0
            for i in order[8*offset:8*offset+8]:
                h,z,w,logits,y,base=train[i]
                d,_=correction(net,h,z,w)
                p=prediction(logits,d)
                value=r.loss(p,y)/8
                value.backward()
                total+=value.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if n==2:
                assert all(p.grad.norm()>0 for p in net.parameters())
            opt.step()
            elapsed+=r.now()-t
            if n%25==0:
                r.record('train',step=n,loss=total.item(),mean_step_s=elapsed/n)
        if n in r.STEPS:
            train.verify_validation()
            metrics,jac=evaluate(cache,net,frozen if not n else None)
            if not n:
                assert metrics==LOG['ssa',0]['metrics'] and jac==LOG['ssa',0]['jaccard']
            r.record('eval',step=n,metrics=metrics,jaccard=jac,alpha=net.alpha.item())
            torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')
            variation(net,cache,n)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    np.testing.assert_array_equal(train.used,np.load(P7/'training_cells.npy'))
    r.record('trained',train_seconds=elapsed,with_eval=r.now()-start,peak=r.peak(),draws=8000)
    return net.eval().requires_grad_(False)


def route(net,h,z,w,donors,check):
    # All donors refer to the same genomic block and orientation as their recipient.
    x = h[0].T.float().reshape(96,64,1536)
    q = heads(net.combine(net.local(x.mean(1))[None],net.cell(z)[:,None],z))*.25
    k,v = heads(net.key(x)),heads(net.value(x))
    pool = net.pool(x).softmax(1).unsqueeze(-1)
    score = torch.einsum('cbhd,ghd->cbhg',q,(pool*k).sum(1))
    gist = torch.einsum('cbhg,ghd->cbhd',score.softmax(-1),(pool*v).sum(1))
    top = score.mean(2).topk(4).indices
    if check:
        scores_full = score[:64].mean(2)
    del score
    # Commute the linear output projection with the recipient's linear readout.
    proj = torch.einsum('cgd,gdi->cgi',w.reshape(-1,4,384),net.out.weight.reshape(4,384,64)).reshape(-1,4,4,16)
    fixed = torch.einsum('cbhd,cghd->cbg',gist,proj)
    c = len(z)
    ids = top[donors].reshape(41,c*96,4)
    # Calculate each requested recipient/block/chunk once. Recombine its conditional
    # value with log partition weights to recover a single softmax over 256 tokens.
    mask = torch.zeros(c*96,96,dtype=torch.bool,device='cuda')
    mask.scatter_(1,ids.permute(1,0,2).reshape(c*96,-1),True)
    chunks,rows = mask.T.nonzero(as_tuple=True)
    counts = mask.sum(0).tolist()
    lookup = torch.empty((c*96*96,4,5),device='cuda')
    flat = q.flatten(0,1)
    for j,rr in enumerate(rows.split(counts)):
        if not len(rr):
            continue
        logits = torch.bmm(flat[rr].transpose(0,1),k[j].permute(1,2,0))
        val = torch.bmm(logits.softmax(-1),v[j].transpose(0,1)).transpose(0,1)
        dot = torch.einsum('rhd,rghd->rhg',val,proj[rr//96])
        lookup[rr*96+j] = torch.cat([logits.logsumexp(-1).T[...,None],dot],-1)
    offsets = torch.arange(c*96,device='cuda')[:,None]*96
    out = []
    for ix in ids.split(2):
        entry = lookup[ix+offsets]
        logz,dot = entry[...,0],entry[...,1:]
        raw = (logz.softmax(2)[...,None]*dot).sum((2,3)).reshape(-1,c,96,4)
        out.append(net.alpha*(fixed+raw))
    delta = torch.cat(out)
    if check:
        u,t = net(h,z[:64][None])
        small = z[:64]
        qs = heads(net.combine(net.local(x.mean(1))[None],net.cell(small)[:,None],small))*.25
        ss = torch.einsum('cbhd,ghd->cbhg',qs,(pool*k).sum(1)).mean(2)
        assert torch.equal(t,ss.topk(4).indices)
        torch.testing.assert_close(ss,scores_full,rtol=2e-5,atol=2e-5)
        changed = (t.sort(-1).values!=top[:64].sort(-1).values).any(-1)
        r.record('batch_check',order_or_set=(t!=top[:64]).any(-1).sum().item(),
                 sets=changed.sum().item(),max_score_diff=(ss-scores_full).abs().max().item())
        assert torch.equal(scores_full.topk(4).indices,top[:64])
        for i in [0,1,21]:
            idx = ids[i,:64*96].reshape(64,96,4)
            l = torch.einsum('cbhd,cbthd->cbht',q[:64],k[idx].flatten(2,3))
            a = torch.einsum('cbht,cbthd->cbhd',l.softmax(-1),v[idx].flatten(2,3))
            update = net.alpha*net.out((gist[:64]+a).flatten(2))
            ref = (update*w[:64,None]).reshape(64,96,4,384).sum(-1)
            if not i:
                torch.testing.assert_close(u[~changed],update[~changed],atol=1e-5,rtol=1e-4)
            error = (delta[i,:64]-ref).abs().max().item()
            assert error < 2e-5
            r.record('direct_check',condition=i,max_abs=error)
    return delta


@torch.no_grad()
def developmental(model,net):
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    z,sizes,donors = ev.panel()
    n = sum(sizes)
    params = ev.weights(model,z)
    w = torch.cat([p[0][0,:,:,0].float() for p in params])[:n]
    z = z[:n]
    fa = ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = ev.F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(41,16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(41,len(peaks),2,device='cuda')
    sq = torch.zeros(41,device='cuda',dtype=torch.float64)
    start = r.now()
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        strands = []
        for xs in (x,x[::-1,::-1].copy()):
            h,base,_ = ev.strand(model,params,xs,n)
            strands.append((base,route(net,h,z,w,donors,j==0),net.factors(h)))
        slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
        for pos in [0,*range(1,41,2)]:
            sl = slice(pos,1 if pos==0 else pos+2)
            l,b = [ev.F.softplus(base[None]+torch.einsum('scbg,btg->scbt',d[sl],factors).flatten(2)) for base,d,factors in strands]
            p = ((l+b.flip(-1))*.5).clamp_min_(1e-8)*seq
            sums[sl] += p.sum(-1)@mat
            for ix,g,lo,hi in slices:
                acc[sl,ix] = p[:,:,lo:hi].sum(-1)@mat[:,g:g+2]
            if pos==0:
                ref = p[0].clone()
                sq[0] += ref.square().sum()
            else:
                sq[sl] += (p-ref).square().sum((1,2))
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/'totals.npz',windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy(),sq=sq.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    A,S = acc.cpu().numpy(),sums.cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=['P11B']+ev.NAMES[6:]).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


if __name__=='__main__':
    verify=r.OUT.parent/'run-57072340/metrics.jsonl'
    assert json.loads(verify.read_text().splitlines()[-1])['event']=='passed'
    torch.manual_seed(0)
    ds,ids,_=setup()
    model=r.frozen()
    net=train(model,ds,ids)
    del ds
    torch.cuda.empty_cache()
    developmental(model,net)
