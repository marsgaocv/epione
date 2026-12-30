"""P27. P15 optimizer and draws from the official step 4000 weights."""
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
    if n in (0,1000):
        pred=torch.cat(preds).cpu().numpy()
        if n==0:
            with np.load(base/'standard.npz') as ref:
                np.testing.assert_array_equal(torch.cat(truth).cpu().numpy(),ref['target'])
                check_baseline('ATAC',pred,ref[name])
        np.save(r.OUT/f'pred-{n}.npy',pred)
    r.record('eval',step=n,metrics=m)
    torch.save(model.cell_state_to_conv.state_dict(),r.OUT/f'readout-{n}.pt')


def fit(model,initial,cache,targets,emb,cells,which):
    head=model.cell_state_to_conv=copy.deepcopy(initial).requires_grad_(True)
    assert {p for p in model.parameters() if p.requires_grad}==set(head.parameters())
    groups=param_groups(model,2e-4,4e-4,1e-6)
    opt,sched=make_optimizer(model,groups,SimpleNamespace(warmup=200),1000)
    assert set(p for g in groups for p in g['params'])==set(head.parameters())
    torch.manual_seed(0)
    half=torch.arange(64,device='cuda')//32
    r.record('config',readout=sum(p.numel() for p in head.parameters()),start=0,end=1000,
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
        r.record('train',step=n,atac=a,stage=b,total=a+b,paired=num,raw_kl=k/num if num else None,
                 mean_step_s=elapsed/n,lr=lr,grad=grad.item())
        if check:
            changes=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),before)]
            disps=[(x.detach()-y).norm().item() for x,y in zip(head.parameters(),start_params)]
            if n>1:
                assert all(d>0 for d in disps) and sum(changes)>0
            r.record('updates',step=n,update_l2=float(np.linalg.norm(changes)),
                     displacement_l2=float(np.linalg.norm(disps)),changed=sum(d>0 for d in disps))
            del before
        if n in r.STEPS:
            evaluate(model,cache,n)
            torch.cuda.reset_peak_memory_stats()
    assert np.array_equal(used,cells[:,:,0]>=0) and used.sum()==8000
    assert all(p.grad is None for p in initial.parameters())
    torch.save(dict(step=1000,readout=head.state_dict(),optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state()),r.OUT/'resume-1000.pt')
    model.cell_state_to_conv=initial
    assert r.fingerprint(model)==fp
    r.record('trained',train_seconds=elapsed,peak=peak,paired=int((which>=0).sum()),frozen_verified=True)
    return head.eval().requires_grad_(False)



import sys
from pilot26 import run26 as q
from pilot26.run26 import replace, extend, state, select
base=r.OUT.parent/'run-57255573'
name={'A':'F524','B':'F1','C':'S6'}[sys.argv[2]]
mode=next(d for d,v in q.methods.items() if v==name)
methods={mode:'before',(mode[0],-1,'after'):'after'}

def check_baseline(panel,x,y):
    err=x.astype(float)-y
    rel=float(np.linalg.norm(err)/np.linalg.norm(y))
    r.record('baseline',panel=panel,max_abs=float(abs(err).max()),relative=rel,exact=bool(np.array_equal(x,y)))
    assert rel<1e-5

@torch.no_grad()
def cache_dna(model,ds,ids):
    cache,targets,samples=[],[],[]
    fa=ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    torch.cuda.reset_peak_memory_stats()
    elapsed=0.
    start=r.now()
    with replace(model,mode):
        for i in range(320):
            ds.reader.capture=i<256
            x,rc,y,z=ds[i]
            w=ds.intervals.iloc[i]
            assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]]) and w.end-w.start==196608
            if mode[0]:
                long=ev._window_onehot(fa,w.chrom,int(w.start),int(w.end),425984)
                assert long.shape==(1048576,4) and np.array_equal(long[262144:-262144],x.numpy())
                x=torch.from_numpy(long)
            if i>=256:
                samples.append((x.T[None],z[None]))
            seq=x.T[None].cuda()
            t=r.now()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=model.forward_seq_to_emb(seq)
            elapsed+=r.now()-t
            assert h.shape==(1,1536,6144) and h.isfinite().all()
            cache.append((h.cpu(),z[None],y[None]))
            if i<256:
                target=r.binned_targets(ds)
                np.testing.assert_array_equal(target[ids[i]].toarray().T,y.numpy())
                targets.append(target)
            if i==0 or (i+1)%80==0:
                r.record('cache',windows=i+1,peak=r.peak(),encoder=elapsed,wall=r.now()-start)
    fa.close()
    return cache,targets,samples

@torch.no_grad()
def bench(model,samples,n):
    times=[]
    peaks=[]
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    with replace(model,mode):
        for j,(x,z) in enumerate(samples[:1]*5+samples):
            x,z=x.cuda(),z.cuda()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start.record()
            pred=q.infer(model,x,z)
            end.record()
            torch.cuda.synchronize()
            if j>=5:
                times.append(start.elapsed_time(end))
                peaks.append(r.peak())
                np.testing.assert_array_equal(pred.cpu().numpy()[0],saved[j-5])
            del pred
    r.record('inference',step=n,ms=times,peak=max(peaks))

@torch.no_grad()
def developmental(model,initial,trained):
    peaks = pd.read_csv(ev.HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(ev.HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert peaks.wi.nunique()==610
    peaks[['wi','logFC']].to_csv(r.OUT/'panel.tsv',sep='\t',index=False)
    z,sizes,_ = ev.panel()
    n = sum(sizes)
    fa = ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = ev.F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(len(methods),16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(len(methods),len(peaks),2,device='cuda')
    torch.cuda.reset_peak_memory_stats()
    start = r.now()
    output='totals.npz'
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        x = ev._window_onehot(fa,window.chrom,int(window.start),int(window.end),ev.FLANK)
        seq = torch.tensor((x[ev.FLANK:ev.FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        inputs=(x,extend(fa,window,x))
        state.routes.clear()
        x=inputs[mode[0]]
        both=[[],[]]
        with replace(model,mode):
            for xs in (x,x[::-1,::-1].copy()):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    h=model.forward_seq_to_emb(torch.from_numpy(xs)[None].permute(0,2,1).cuda())
                for m,head in enumerate((initial,trained)):
                    model.cell_state_to_conv=head
                    params=ev.weights(model,z)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=torch.cat([r.batch_conv(h,w.to(h.dtype),b.to(h.dtype))[0] for w,b in params],0)
                        both[m].append(ev.F.softplus(logits).float()[:n])
                    del logits,params
                del h
            for m,plain in enumerate(both):
                slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
                p=((plain[0]+plain[1].flip(-1))*.5).clamp_min_(1e-8)*seq
                sums[m]+=p.sum(-1)@mat
                for ix,g,lo,hi in slices:
                    acc[m,ix]=p[:,lo:hi].sum(-1)@mat[:,g:g+2]
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',windows=j+1,peak=r.peak())
            np.savez(r.OUT/output,windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy())
    ids = np.array([2*ev.TYPES.index(t) for t in peaks.celltype])
    limit=len(methods)
    A,S = acc[:limit].cpu().numpy(),sums[:limit].cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all()
    pd.DataFrame(fc.T,columns=list(methods.values())).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    assert (r.OUT/'panel.tsv').read_bytes()==(base/'panel.tsv').read_bytes()
    check_baseline('Log2FC',fc[0],pd.read_csv(base/'fc.tsv',sep='\t')[name].values)
    r.record('developmental',elapsed=r.now()-start)



if __name__=='__main__':
    torch.manual_seed(0)
    assert 'L40S' in torch.cuda.get_device_name()
    model,fp=q.load_axis()
    assert fp==json.loads((base/'metrics.jsonl').read_text().splitlines()[0])['fingerprint']
    ds,ids,_=setup()
    assert (r.OUT/'windows.tsv').read_bytes()==(base/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(base/'cell_indices.npy'))
    state.rng=torch.Generator(device='cuda')
    with np.load(SRC/'sampling.npz') as ref:
        cells,which=ref['cells'],ref['triples']
    assert (which>=0).sum()==3990
    initial=model.cell_state_to_conv
    cache,targets,samples=cache_dna(model,ds,ids)
    trained=fit(model,initial,cache,targets,ds.embedding,cells,which)
    trained.zero_grad(set_to_none=True)
    del cache,targets,ds
    torch.cuda.empty_cache()
    for step,head in [(0,initial),(1000,trained)]:
        model.cell_state_to_conv=head
        saved=np.load(r.OUT/f'pred-{step}.npy',mmap_mode='r')
        bench(model,samples,step)
    del samples
    developmental(model,initial,trained)
    model.cell_state_to_conv=initial
    assert r.fingerprint(model)==fp
    r.record('verified',unchanged=True,arm=name)
