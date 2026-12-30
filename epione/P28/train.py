"""P28: same P27 samples, readout, losses and scheduler, plus Transformer LoRA."""
import sys,json,hashlib,os,shutil
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np,pandas as pd
from epione.models.aceso._decoder import make_optimizer,param_groups
from pilot13.train import SRC,forward,metrics,setup,r,ev,within_kl
from pilot26 import run26 as q
from pilot26.run26 import replace,extend,state
from grad28 import train_core,verify_core
q.fused=train_core
base=r.OUT.parent/'run-57255573'
smoke=sys.argv[2]=='smoke'
prior={e['step']:e for e in map(json.loads,(r.OUT.parent/'run-57271654/metrics.jsonl').read_text().splitlines()) if e['event']=='train'}

def frozen(model):
    sha=hashlib.sha256()
    for n,p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None
            sha.update(p.detach().cpu().contiguous().view(torch.uint8).numpy())
    return sha.hexdigest()

def enable(model):
    chosen={}
    for i,blk in enumerate(model.ag.tower.blocks):
        for module,path in [('mha','q_proj'),('mha','v_proj'),('mlp','fc1'),('mlp','fc2')]:
            layer=getattr(blk[module],path)
            for side in ['lora_A','lora_B']:
                t=getattr(layer,side).weight
                chosen[f'{i}.{path}.{side}']=t.requires_grad_(True)
    assert len(chosen)==72
    model.cell_state_to_conv.requires_grad_(True)
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert set(params.values())==set(chosen.values())|set(model.cell_state_to_conv.parameters()) and len(params)==80
    return params

def check_baseline(panel,x,y):
    err=x.astype(float)-y
    rel=float(np.linalg.norm(err)/np.linalg.norm(y))
    r.record('baseline',panel=panel,max_abs=float(abs(err).max()),relative=rel,exact=bool(np.array_equal(x,y)))
    assert rel<1e-5

class Panel:
    def __init__(self,model,ds,ids,index):
        self.model=model
        self.samples={}
        self.targets={}
        self.cnn={}
        self.space=18*2**30
        self.fa=ev.pysam.FastaFile(str(ev.ROOT/'genome/mm10/mm10.fa'))
        self.ds=ds
        self.seconds=0.
        self.hits=0
        self.calls=0
        self.disk=Path(os.environ['L_SCRATCH_JOB'])
        t=r.now()
        for i in index:
            ds.reader.capture=i<256
            x,rc,y,z=ds[i]
            w=ds.intervals.iloc[i]
            assert not rc and np.array_equal(z.numpy(),ds.embedding[ids[i]]) and w.end-w.start==196608
            if mode[0]:
                long=ev._window_onehot(self.fa,w.chrom,int(w.start),int(w.end),425984)
                assert np.array_equal(long[262144:-262144],x.numpy())
                x=torch.from_numpy(long)
            self.samples[i]=(x.T[None],z[None],y[None])
            if i<256:
                target=r.binned_targets(ds)
                np.testing.assert_array_equal(target[ids[i]].toarray().T,y.numpy())
                self.targets[i]=target
        self.fa.close()
        r.record('panel',wall=r.now()-t,windows=len(index),local_free_GiB=shutil.disk_usage(self.disk).free/2**30)
    def features(self,i):
        if i in self.cnn:
            self.hits+=1
            item=self.cnn[i]
            trunk,inter,L=torch.load(item,map_location='cpu',mmap=True,weights_only=True) if isinstance(item,Path) else item
            def restore(item):
                tensor,stride=item
                x=tensor.cuda()
                if x.stride()==stride:return x
                return torch.empty_strided(x.size(),stride,dtype=x.dtype,device=x.device).copy_(x)
            return restore(trunk),None,{k:restore(v) for k,v in inter.items()},L
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            start=r.now()
            trunk,_,inter,L=self.model.lower(self.samples[i][0].cuda(),0)
            self.calls+=1
            self.seconds+=r.now()-start
            size=sum(x.numel()*x.element_size() for x in [trunk,*inter.values()])
            if self.calls==1:r.record('cnn',bytes_per_window=size)
            if self.space>=size or (shutil.disk_usage(self.disk).free>size+50*2**30):
                def pack(x):return (x.contiguous().cpu(),tuple(x.stride()))
                item=(pack(trunk),{k:pack(v) for k,v in inter.items()},L)
                if self.space>=size:
                    self.cnn[i]=item
                    self.space-=size
                else:
                    path=self.disk/f'cnn-{i}.pt'
                    torch.save(item,path)
                    self.cnn[i]=path
            return trunk,None,inter,L
    def encode(self,i):
        features=self.features(i)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.upper(*features,0)

@torch.no_grad()
def evaluate(model,panel,n,params):
    model.eval()
    losses,preds,truth=[],[],[]
    with replace(model,mode):
        for i in sorted(panel.samples):
            if smoke and i!=256:continue
            x,z,y=panel.samples[i]
            p=forward(model,None,panel.encode(i),z.cuda())[0]
            if i<256:losses.append(r.loss(p,y.cuda()))
            else:
                preds.append(p)
                truth.append(y.cuda())
    pred=torch.cat(preds).cpu().numpy()
    if n==0:
        with np.load(base/'standard.npz') as ref:
            np.testing.assert_array_equal(torch.cat(truth).cpu().numpy(),ref['target'][:len(pred)])
            check_baseline('ATAC',pred,ref[name][:len(pred)])
    if smoke:return
    m=metrics(preds,truth)
    m['train_loss']=torch.stack(losses).mean().item()
    if n in (0,1000):np.save(r.OUT/f'pred-{n}.npy',pred)
    r.record('eval',step=n,metrics=m)
    torch.save({k:t.detach().cpu() for k,t in params.items()},r.OUT/f'adapters-{n}.pt')

def fit(model,panel,emb,cells,which,params):
    groups=param_groups(model,2e-4,4e-4,1e-6)
    opt,sched=make_optimizer(model,groups,SimpleNamespace(warmup=200),1000)
    assert set(p for g in groups for p in g['params'])==set(params.values())
    torch.manual_seed(0)
    half=torch.arange(64,device='cuda')//32
    r.record('config',arm=name,readout=sum(p.numel() for p in model.cell_state_to_conv.parameters()),
             lora=sum(p.numel() for k,p in params.items() if 'lora_' in k),
             groups=[(g['initial_lr'],g['weight_decay'],g['eps'],len(g['params'])) for g in groups],
             warmup=200,seed=0,gpu=torch.cuda.get_device_name())
    if smoke:
        panel.space=0
        for i in panel.samples:panel.features(i)
        assert len(panel.cnn)==17
    if not smoke:
        start=r.now()
        torch.cuda.reset_peak_memory_stats()
        for i in range(320):
            panel.features(i)
            if (i+1)%80==0:
                r.record('cache',windows=i+1,stored=len(panel.cnn),encoder=panel.seconds,wall=r.now()-start,peak=r.peak())
    evaluate(model,panel,0,params)
    fixed=[p for p in model.parameters() if not p.requires_grad]
    versions=[p._version for p in fixed]
    torch.cuda.reset_peak_memory_stats()
    initial={k:p.detach().clone() for k,p in params.items()}
    elapsed=peak=0.
    used=np.zeros_like(which,dtype=bool)
    for n in range(1,3 if smoke else 1001):
        epoch,offset=divmod(n-1,32)
        if offset==0:order=np.random.default_rng((0,epoch)).permutation(256)
        t=r.now()
        model.cell_state_to_conv.train(n>200)
        opt.zero_grad(set_to_none=True)
        values=torch.zeros(3,device='cuda')
        num=0
        with replace(model,mode):
            for i in order[offset*8:offset*8+8]:
                idx=cells[epoch,i]
                assert not used[epoch,i] and idx.min()>=0
                used[epoch,i]=True
                h=panel.encode(i)
                z=torch.from_numpy(emb[idx])[None].cuda()
                y=torch.from_numpy(panel.targets[i][idx].toarray().T.copy())[None].cuda()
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
                del h,p,pred,target,main,extra
        assert all(p.grad is not None for p in params.values())
        if n in (1,2,100,200,250,500,1000):
            norms={k:p.grad.norm().item() for k,p in params.items()}
            r.record('gradients',step=n,norms=norms)
            assert min(norms.values())>0
        grad=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        lr=opt.param_groups[0]['lr']
        assert lr==prior[n]['lr'] and num==prior[n]['paired']
        opt.step()
        sched.step()
        a,b,k=values.tolist()
        elapsed+=r.now()-t
        peak=max(peak,r.peak())
        assert versions==[p._version for p in fixed]
        r.record('train',step=n,atac=a,stage=b,total=a+b,paired=num,raw_kl=k/num if num else None,
                 mean_step_s=elapsed/n,lr=lr,grad=grad.item(),peak=peak)
        if n in r.STEPS and not smoke:
            torch.save(dict(step=n,model={k:p.detach() for k,p in params.items()},optimizer=opt.state_dict(),scheduler=sched.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),r.OUT/'resume.pt')
            evaluate(model,panel,n,params)
            torch.cuda.reset_peak_memory_stats()
    model.eval()
    changed=sum(not torch.equal(initial[k],p) for k,p in params.items())
    assert changed==80
    if not smoke:assert np.array_equal(used,cells[:,:,0]>=0) and used.sum()==8000
    r.record('trained',train_seconds=elapsed,peak=peak,paired=int(((which>=0)&used).sum()),
             changed=changed,cnn_s=panel.seconds,cnn_calls=panel.calls,cache_hits=panel.hits)
    opt.zero_grad(set_to_none=True)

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
def developmental(model):
    methods={mode:'after'}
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
        for m,d in enumerate(methods):
            x=inputs[d[0]]
            with replace(model,d):
                plain=[]
                for strand,xs in enumerate((x,x[::-1,::-1].copy())):
                    q.select(64+2*j+strand)
                    _,_,strand_pred=ev.strand(model,ev.weights(model,z),xs,n)
                    plain.append(strand_pred)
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
    r.record('developmental',elapsed=r.now()-start)



def run(arm):
    global name,mode,saved
    name={'A':'F524','B':'F1','C':'S6'}[arm]
    mode=next(d for d,v in q.methods.items() if v==name)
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
    params=enable(model)
    fixed=frozen(model)
    index=[*np.random.default_rng((0,0)).permutation(256)[:16],256] if smoke else range(320)
    panel=Panel(model,ds,ids,index)
    if not smoke:
        samples=[panel.samples[i][:2] for i in range(256,320)]
        saved=np.load(base/'standard.npz')[name]
        bench(model,samples,0)
    fit(model,panel,ds.embedding,cells,which,params)
    assert fixed==frozen(model)
    for entry in panel.cnn.values():
        if isinstance(entry,Path):entry.unlink()
    del panel,ds
    torch.cuda.empty_cache()
    if not smoke:
        saved=np.load(r.OUT/'pred-1000.npy',mmap_mode='r')
        bench(model,samples,1000)
        del samples
        model.requires_grad_(False)
        fingerprint=r.fingerprint(model)
        developmental(model)
        assert r.fingerprint(model)==fingerprint
    r.record('verified',unchanged=True,arm=name,frozen_sha=fixed)

if __name__=='__main__':
    if smoke:
        torch.manual_seed(0)
        verify_core(r.record)
    for arm in ('ABC' if smoke else sys.argv[2]):
        run(arm)
        torch.cuda.empty_cache()

