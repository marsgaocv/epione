"""Two paired readout fine-tunes. Replay P11-C window and cell draws."""
import copy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from epione.models.aceso._decoder import make_optimizer, param_groups
from pilot11a.train import within_kl, setup, r, LOG, ev, adamw
from pilot11b.train import PositionSSA, correction, prediction, variation, route
from adapter import jaccard
from diagnose_p2 import metrics

SRC = r.OUT.parent/'run-57078300'


@torch.no_grad()
def cache_panel(model,ds,ids):
    cache,targets=[],[]
    for i in range(320):
        ds.reader.capture=i<256
        x,rc,y,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=model.forward_seq_to_emb(x.T[None].cuda())
        assert h.shape==(1,1536,6144)
        cache.append((h.cpu(),z[None],y[None]))
        if i<256:
            t=r.binned_targets(ds)
            np.testing.assert_array_equal(t[ids[i]].toarray().T,y.numpy())
            targets.append(t)
        if (i+1)%80==0:
            r.record('cache',windows=i+1,peak=r.peak())
    return cache,targets


def forward(model,net,h,z):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        w,b=model.forward_cell_embs_only(z)
        logits=r.batch_conv(h,w.to(h.dtype),b.to(h.dtype))
    if net is None:
        return torch.nn.functional.softplus(logits.float()).transpose(1,2),None,w
    d,top=correction(net,h,z,w)
    return prediction(logits,d),top,w


@torch.no_grad()
def evaluate(model,net,cache,n):
    model.eval()
    if net is not None:
        net.eval()
    losses,preds,truth,overlap=[],[],[],[]
    spatial=[None]*256
    for i,item in enumerate(cache):
        h,z,y=(v.cuda() for v in item)
        p,top,w=forward(model,net,h,z)
        assert p.shape==y.shape
        if i<256:
            losses.append(r.loss(p,y))
        else:
            preds.append(p)
            truth.append(y)
            if net is not None:
                overlap.append(jaccard(top))
                # Only for the immediate within-block diagnostic.
                spatial.append((h,z,w))
    m=metrics(preds,truth)
    m['train_loss']=torch.stack(losses).mean().item()
    if not n:
        for k,v in LOG['ssa',0]['metrics'].items():
            assert abs(m[k]-v)<1e-7,(k,m[k],v)
    jac=torch.stack(overlap).mean().item() if overlap else None
    r.record('eval',step=n,metrics=m,alpha=net.alpha.item() if net is not None else None,jaccard=jac)
    if net is not None:
        if not n:
            assert jac==LOG['ssa',0]['jaccard']
        variation(net,spatial,n)
        torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')
    torch.save(model.cell_state_to_conv.state_dict(),r.OUT/f'readout-{n}.pt')


def fit(model,initial,cache,targets,emb,cells,which,arm):
    torch.manual_seed(0)
    head=model.cell_state_to_conv=copy.deepcopy(initial).requires_grad_(True)
    net=PositionSSA().cuda() if arm=='B' else None
    assert all(torch.equal(x,y) for x,y in zip(initial.parameters(),head.parameters()))
    if net is not None:
        ref=ev.load(SRC/'ssa-0.pt')
        assert all(torch.equal(p.cpu(),ref[k]) for k,p in net.state_dict().items())
    assert {p for p in model.parameters() if p.requires_grad}==set(head.parameters())
    groups=param_groups(model,2e-4,4e-4,1e-6)
    opt,sched=make_optimizer(model,groups,SimpleNamespace(warmup=200),1000)
    assert set(p for g in groups for p in g['params'])==set(head.parameters())
    ssa=adamw(net,pilot7=True) if net is not None else None
    # Identical dropout stream regardless of adapter construction.
    torch.manual_seed(0)
    half=torch.arange(64,device='cuda')//32
    r.record('config',arm=arm,readout=sum(p.numel() for p in head.parameters()),
             adapter=sum(p.numel() for p in net.parameters()) if net is not None else 0,
             groups=[(g['initial_lr'],g['weight_decay'],g['eps'],len(g['params'])) for g in groups],
             warmup=200,steps=1000,seed=0,gpu=torch.cuda.get_device_name())
    evaluate(model,net,cache,0)
    torch.cuda.reset_peak_memory_stats()
    elapsed=peak=0.
    used=np.zeros_like(which,dtype=bool)
    for n in range(1,1001):
        epoch,offset=divmod(n-1,32)
        if offset==0:
            order=np.random.default_rng((0,epoch)).permutation(256)
        t=r.now()
        head.train(n>200)  # only dropout changes in this MLP
        opt.zero_grad(set_to_none=True)
        if net is not None:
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
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        if net is not None:
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if n==2:
                assert all(p.grad.norm()>0 for p in net.parameters())
        check=n in (1,2,100,200,250,500,1000)
        if check:
            assert all(p.grad is not None and p.grad.norm()>0 for p in head.parameters())
            before=[p.detach().clone() for p in head.parameters()]
        lr=opt.param_groups[0]['lr']
        opt.step()
        sched.step()
        if net is not None:
            ssa.step()
        a,b,k=values.tolist()
        elapsed+=r.now()-t
        peak=max(peak,r.peak())
        r.record('train',step=n,atac=a,stage=b,total=a+b,paired=num,raw_kl=k/num if num else None,
                 mean_step_s=elapsed/n,lr=lr,grad=grad.item())
        if check:
            changes=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),before)]
            disps=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),initial.parameters())]
            if n>1:
                assert all(d>0 for d in disps) and sum(changes)>0
            r.record('updates',step=n,update_l2=float(np.linalg.norm(changes)),
                     displacement_l2=float(np.linalg.norm(disps)),changed=sum(d>0 for d in disps))
            del before
        if n in r.STEPS:
            evaluate(model,net,cache,n)
            torch.cuda.reset_peak_memory_stats()
    assert np.array_equal(used,cells[:,:,0]>=0) and used.sum()==8000
    assert all(p.grad is None for p in initial.parameters())
    model.cell_state_to_conv=initial
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('trained',train_seconds=elapsed,peak=peak,paired=int((which>=0).sum()),frozen_verified=True)
    return head.eval().requires_grad_(False),net.eval().requires_grad_(False) if net is not None else None


@torch.no_grad()
def developmental(model,heads,net):
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    z,sizes,donors = ev.panel()
    n = sum(sizes)
    full = z
    z = z[:n]
    fa = ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = ev.F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(42,16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(42,len(peaks),2,device='cuda')
    sq = torch.zeros(41,device='cuda',dtype=torch.float64)
    torch.cuda.reset_peak_memory_stats()
    start = r.now()
    shared_s = a_s = 0.
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        strands = []
        plain=[]
        for xs in (x,x[::-1,::-1].copy()):
            t=r.now()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=model.forward_seq_to_emb(torch.from_numpy(xs)[None].permute(0,2,1).cuda())
            shared_s+=r.now()-t
            for label in ('A','B'):
                t=r.now()
                model.cell_state_to_conv=heads[label]
                params=ev.weights(model,full)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    base=torch.cat([r.batch_conv(h,ww.to(h.dtype),bb.to(h.dtype))[0] for ww,bb in params],0)[:n].float()
                if label=='A':
                    plain.append(ev.F.softplus(base))
                    a_s+=r.now()-t
                else:
                    w=torch.cat([p[0][0,:,:,0].float() for p in params])[:n]
            strands.append((base,route(net,h,z,w,donors,j==0),net.factors(h)))
        slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
        t=r.now()
        p=((plain[0]+plain[1].flip(-1))*.5).clamp_min_(1e-8)*seq
        sums[41]+=p.sum(-1)@mat
        for ix,g,lo,hi in slices:
            acc[41,ix]=p[:,lo:hi].sum(-1)@mat[:,g:g+2]
        a_s+=r.now()-t
        del p,plain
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
    pd.DataFrame(fc.T,columns=['P13B']+ev.NAMES[6:]+['P13A']).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',shared_dna_s=shared_s,readout_a_s=a_s,developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


if __name__=='__main__':
    torch.manual_seed(0)
    root=r.OUT
    ds,ids,_=setup()
    assert (root/'windows.tsv').read_bytes()==(SRC/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(SRC/'cell_indices.npy'))
    with np.load(SRC/'sampling.npz') as ref:
        cells,which=ref['cells'],ref['triples']
    assert (which>=0).sum()==3990
    model=r.frozen()
    initial=model.cell_state_to_conv
    cache,targets=cache_panel(model,ds,ids)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    heads={}
    for arm in ('A','B'):
        r.OUT=root/arm
        r.OUT.mkdir()
        heads[arm],net=fit(model,initial,cache,targets,ds.embedding,cells,which,arm)
    del cache,targets,ds
    r.OUT=root
    torch.cuda.empty_cache()
    developmental(model,heads,net)
    model.cell_state_to_conv=initial
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('verified',frozen=True)
