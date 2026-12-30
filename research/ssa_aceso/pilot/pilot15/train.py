"""Second 1,000 readout-only steps from P13-A, with P14's exact draw stream."""
import copy
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from epione.models.aceso._decoder import make_optimizer, param_groups
from pilot13.train import (SRC, cache_panel, forward, metrics, setup, r, LOG, ev,
                           within_kl, PositionSSA)

P13 = r.OUT.parent/'run-57086898'
P14 = r.OUT.parent/'run-57098311'
prior = {(e['event'],e.get('step')):e for e in map(json.loads,(P13/'A/metrics.jsonl').read_text().splitlines())}


@torch.no_grad()
def evaluate(model,cache,n):
    model.eval()
    losses,preds,truth=[],[],[]
    for i,item in enumerate(cache):
        h,z,y=(v.cuda() for v in item)
        p=forward(model,None,h,z)[0]
        if i<256:
            losses.append(r.loss(p,y))
        else:
            preds.append(p)
            truth.append(y)
    m=metrics(preds,truth)
    m['train_loss']=torch.stack(losses).mean().item()
    if n==0:
        assert m==prior['eval',1000]['metrics']
    r.record('eval',step=1000+n,metrics=m)
    torch.save(model.cell_state_to_conv.state_dict(),r.OUT/f'readout-{1000+n}.pt')


def fit(model,initial,cache,targets,emb,cells,which):
    head=model.cell_state_to_conv=copy.deepcopy(initial).requires_grad_(True)
    head.load_state_dict(ev.load(P13/'A/readout-1000.pt'),strict=True)
    assert {p for p in model.parameters() if p.requires_grad}==set(head.parameters())
    groups=param_groups(model,2e-4,4e-4,1e-6)
    opt,sched=make_optimizer(model,groups,SimpleNamespace(warmup=200),1000)
    assert set(p for g in groups for p in g['params'])==set(head.parameters())
    torch.manual_seed(0)
    half=torch.arange(64,device='cuda')//32
    r.record('config',readout=sum(p.numel() for p in head.parameters()),start=1000,end=2000,
             groups=[(g['initial_lr'],g['weight_decay'],g['eps'],len(g['params'])) for g in groups],
             warmup=200,seed=0,gpu=torch.cuda.get_device_name(),resume='weights only')
    evaluate(model,cache,0)
    frozen=[p for p in model.parameters() if not p.requires_grad]
    versions=[p._version for p in frozen]
    torch.cuda.reset_peak_memory_stats()
    start_params=[p.detach().clone() for p in head.parameters()]
    elapsed=peak=0.
    used=np.zeros_like(which,dtype=bool)
    for n in range(1,1001):
        epoch,offset=divmod(n-1,32)
        if offset==0:
            order=np.random.default_rng((0,epoch)).permutation(256)
        t=r.now()
        head.train(n>200)  # only dropout changes in this MLP
        opt.zero_grad(set_to_none=True)
        values=torch.zeros(3,device='cuda')
        num=0
        for i in order[offset*8:offset*8+8]:
            idx=cells[epoch,i]
            assert not used[epoch,i] and idx.min()>=0
            used[epoch,i]=True
            h=cache[i][0].cuda()
            z=torch.from_numpy(emb[idx])[None].cuda()
            y=torch.from_numpy(targets[i][idx].toarray().T.copy())[None].cuda()
            p,_,_=forward(model,None,h,z)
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
        check=n in (1,2,100,200,250,500,1000)
        if check:
            assert all(p.grad is not None and p.grad.norm()>0 for p in head.parameters())
            before=[p.detach().clone() for p in head.parameters()]
        lr=opt.param_groups[0]['lr']
        assert lr==prior['train',n]['lr'] and num==prior['train',n]['paired']
        opt.step()
        sched.step()
        a,b,k=values.tolist()
        elapsed+=r.now()-t
        peak=max(peak,r.peak())
        assert versions==[p._version for p in frozen]
        r.record('train',step=1000+n,atac=a,stage=b,total=a+b,paired=num,raw_kl=k/num if num else None,
                 mean_step_s=elapsed/n,lr=lr,grad=grad.item())
        if check:
            changes=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),before)]
            disps=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),start_params)]
            if n>1:
                assert all(d>0 for d in disps) and sum(changes)>0
            r.record('updates',step=1000+n,update_l2=float(np.linalg.norm(changes)),
                     displacement_l2=float(np.linalg.norm(disps)),changed=sum(d>0 for d in disps))
            del before
        if n in r.STEPS:
            evaluate(model,cache,n)
            torch.cuda.reset_peak_memory_stats()
    assert np.array_equal(used,cells[:,:,0]>=0) and used.sum()==8000
    assert all(p.grad is None for p in initial.parameters())
    torch.save(dict(step=2000,readout=head.state_dict(),optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()),r.OUT/'resume-2000.pt')
    model.cell_state_to_conv=initial
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    r.record('trained',train_seconds=elapsed,peak=peak,paired=int((which>=0).sum()),frozen_verified=True)
    return head.eval().requires_grad_(False)


@torch.no_grad()
def developmental(model):
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    z,sizes,_ = ev.panel()
    n = sum(sizes)
    fa = ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = ev.F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(1,16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(1,len(peaks),2,device='cuda')
    torch.cuda.reset_peak_memory_stats()
    start = r.now()
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        plain=[]
        for xs in (x,x[::-1,::-1].copy()):
            _,base,_=ev.strand(model,ev.weights(model,z),xs,n)
            plain.append(ev.F.softplus(base))
        slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
        p=((plain[0]+plain[1].flip(-1))*.5).clamp_min_(1e-8)*seq
        sums[0]+=p.sum(-1)@mat
        for ix,g,lo,hi in slices:
            acc[0,ix]=p[:,lo:hi].sum(-1)@mat[:,g:g+2]
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/'totals.npz',windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    A,S = acc.cpu().numpy(),sums.cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=['P15']).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


@torch.no_grad()
def benchmark(model,ds,ids):
    # Timing only, after P15 evaluation. Use one forward strand and exclude I/O.
    samples=[]
    for i in range(256,320):
        x,rc,_,z=ds[i]
        assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]])
        samples.append((x.T[None],z[None]))
    for name,readout,adapter in [
        ('P13-A',P13/'A/readout-1000.pt',None),
        ('P13-B',P13/'B/readout-1000.pt',P13/'B/ssa-1000.pt'),
        ('P14',P13/'A/readout-1000.pt',P14/'ssa-1000.pt'),
        ('P15',r.OUT/'readout-2000.pt',None),
        ('Axis-Contrast',None,None)]:
        if readout is None:
            ck=torch.load(r.CK.parent/'decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt',map_location='cpu',weights_only=False)
            assert ck['step']==4000 and len(ck['model'])==156
            assert not model.load_state_dict(ck['model'],strict=False).unexpected_keys
            del ck
        else:
            model.cell_state_to_conv.load_state_dict(ev.load(readout))
        net=None
        if adapter:
            net=PositionSSA().cuda().eval().requires_grad_(False)
            net.load_state_dict(ev.load(adapter))
        model.eval()
        times=[]
        for j,(x,z) in enumerate(samples[:5]+samples):
            x,z=x.cuda(),z.cuda()
            if j==5:
                torch.cuda.reset_peak_memory_stats()
            t=r.now()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=model.forward_seq_to_emb(x)
            pred=forward(model,net,h,z)[0]
            dt=r.now()-t
            assert pred.shape==(1,6144,64) and torch.isfinite(pred).all()
            if j>=5:
                times.append(dt*1000)
            del x,z,h,pred
        r.record('inference',model=name,mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),
                 peak=r.peak(),windows=len(times),warmup=5)
        del net


if __name__=='__main__':
    torch.manual_seed(0)
    ds,ids,_=setup()
    for source in (SRC,P13,P14):
        assert (r.OUT/'windows.tsv').read_bytes()==(source/'windows.tsv').read_bytes()
        np.testing.assert_array_equal(ids,np.load(source/'cell_indices.npy'))
    with np.load(SRC/'sampling.npz') as ref:
        cells,which=ref['cells'],ref['triples']
    assert (which>=0).sum()==3990
    model=r.frozen()
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    cache,targets=cache_panel(model,ds,ids)
    head=fit(model,model.cell_state_to_conv,cache,targets,ds.embedding,cells,which)
    model.cell_state_to_conv=head
    head.zero_grad(set_to_none=True)
    del cache,targets,head
    torch.cuda.empty_cache()
    fingerprint=r.fingerprint(model)
    developmental(model)
    assert r.fingerprint(model)==fingerprint
    r.record('verified',frozen=True)
    benchmark(model,ds,ids)
    r.record('complete',gpu_hours=r.now()/3600)
