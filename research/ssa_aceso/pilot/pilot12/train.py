"""P11-C with a shared, DNA-only selector. All soft attention stays conditional."""
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from pilot11a.train import StageCells, within_kl, setup, r, LOG, ev, adamw, heads
from pilot11b.train import PositionSSA, correction, prediction, evaluate, variation
from audit_p6 import sums, summary
from diagnose_p2 import metrics

SOURCE = r.OUT.parent/'run-57078300'


@torch.no_grad()
def selection(net,d,keys):
    # Retain P11-C's mean over head logits. Hard indices have no gradient.
    dna = heads(net.query_scale*F.normalize(d,dim=-1,eps=1e-6))*.25
    return torch.einsum('cbhd,ghd->cbhg',dna,keys).mean(2)


def attend(net,h,z,trace=False):
    x = h[0].T.float().reshape(-1,64,1536)
    c = z[0].float()
    d = net.local(x.mean(1))[None]
    q = heads(net.combine(d,net.cell(c)[:,None],c))*.25
    k,v = heads(net.key(x)),heads(net.value(x))
    pool = net.pool(x).softmax(1).unsqueeze(-1)
    keys = (pool*k).sum(1)
    scores = torch.einsum('cbhd,ghd->cbhg',q,keys)
    ga = scores.softmax(-1)
    gist = torch.einsum('cbhg,ghd->cbhd',ga,(pool*v).sum(1))
    route = (selection(net,d,keys).expand(len(c),-1,-1)
             if isinstance(net,SharedSSA) else scores.mean(2))
    if isinstance(net,SharedSSA):
        top = route[:1].topk(4).indices.expand(len(c),-1,-1)
    else:
        top = route.topk(4).indices
    raw = torch.einsum('cbhd,cbthd->cbht',q,k[top].flatten(2,3))
    ra = raw.softmax(-1)
    detail = torch.einsum('cbht,cbthd->cbhd',ra,v[top].flatten(2,3))
    retrieved = (gist+detail).flatten(2)
    proj = net.out(retrieved)
    update = net.alpha*proj
    if trace:
        return dict(query=q,route=route,gist_attention=ga,gist=gist,detail=detail,
                    retrieved=retrieved,projected=proj,gated=update),top,ra
    return update,top


class SharedSSA(PositionSSA):
    def forward(self,h,z):
        return attend(self,h,z)


@torch.no_grad()
def trace(net,h,z,w,logits):
    a,t,ra=attend(net,h,z,True)
    delta,idx=correction(net,h,z,w)
    assert torch.equal(idx,t)
    a['delta']=delta
    a['logits']=logits.float()+delta.flatten(1)[None]
    a['predictions']=prediction(logits,delta)
    return a,t,ra


def aligned_sums(t,u,x,y):
    # Compare probabilities at the same absolute chunk and token offset.
    if torch.equal(t,u):
        return sums(x,y)
    matches=t[:,:,:,None]==u[:,:,None,:]
    index=matches.long().argmax(-1)[:,:,None,:,None].expand(-1,-1,4,-1,64)
    aligned=y.unflatten(-1,(4,64)).gather(3,index)*matches.any(-1)[:,:,None,:,None]
    cross=(x.double()*aligned.flatten(-2).double()).sum()
    xx,yy=x.double().square().sum(),y.double().square().sum()
    return torch.stack([xx,yy,(xx+yy-2*cross).clamp_min(0),xx.new_tensor(x.numel())])


@torch.no_grad()
def audit(cache):
    for label,cls,folder in [('P12',SharedSSA,r.OUT),('P11-C',PositionSSA,SOURCE)]:
        data=[json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
        expected={e['step']:e['metrics'] for e in data if e['event']=='eval'}
        net=cls().cuda().eval().requires_grad_(False)
        for step in r.STEPS:
            net.load_state_dict(ev.load(folder/f'ssa-{step}.pt'))
            totals,orig,shuf,truth,jac,sd={ },[],[],[],[],[]
            for i,item in enumerate(cache[256:],256):
                h,z,w,logits,y,_=(v.cuda() for v in item)
                perm=torch.tensor(np.random.default_rng((0,i)).permutation(64),device='cuda')
                a,t,x=trace(net,h,z,w,logits)
                b,u,yatt=trace(net,h,z[:,perm],w,logits)
                if cls is SharedSSA:
                    assert torch.equal(t,t[:1].expand_as(t)) and torch.equal(t,u)
                    sd.append(x.var(dim=0,unbiased=False).mean())
                overlap=(t[:,:,:,None]==u[:,:,None,:]).sum((-1,-2)).double()
                jac.append((overlap/(8-overlap)).mean())
                for key in a:
                    totals[key]=totals.get(key,0)+sums(a[key],b[key])
                totals['token_attention']=totals.get('token_attention',0)+aligned_sums(t,u,x,yatt)
                orig.append(a['predictions'])
                shuf.append(b['predictions'])
                truth.append(y)
            base,shift=metrics(orig,truth),metrics(shuf,truth)
            assert max(abs(v-expected[step][k]) for k,v in base.items())<1e-7
            if sd:
                assert torch.stack(sd).min()>0
            r.record('permutation',model=label,step=step,original=base,shuffled=shift,
                     delta={k:shift[k]-base[k] for k in base},
                     cross_cell_attention_sd=torch.stack(sd).mean().sqrt().item() if sd else None,
                     jaccard=torch.stack(jac).mean().item(),stages={k:summary(v) for k,v in totals.items()})


def route(net,h,z,w,donors,check):
    # All donors refer to the same genomic block and orientation as their recipient.
    x = h[0].T.float().reshape(96,64,1536)
    q = heads(net.combine(net.local(x.mean(1))[None],net.cell(z)[:,None],z))*.25
    k,v = heads(net.key(x)),heads(net.value(x))
    pool = net.pool(x).softmax(1).unsqueeze(-1)
    score = torch.einsum('cbhd,ghd->cbhg',q,(pool*k).sum(1))
    gist = torch.einsum('cbhg,ghd->cbhd',score.softmax(-1),(pool*v).sum(1))
    shared = selection(net,net.local(x.mean(1))[None],(pool*k).sum(1))
    top = shared.topk(4).indices.expand(len(z),-1,-1)
    if check:
        scores_full = score[:64].mean(2)
    del score
    # Commute the linear output projection with the recipient's linear readout.
    proj = torch.einsum('cgd,gdi->cgi',w.reshape(-1,4,384),net.out.weight.reshape(4,384,64)).reshape(-1,4,4,16)
    fixed = torch.einsum('cbhd,cghd->cbg',gist,proj)
    c = len(z)
    ids = top[donors].reshape(41,c*96,4)
    assert torch.equal(ids,ids[:1].expand_as(ids))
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
        assert torch.equal(t,top[:64])
        torch.testing.assert_close(ss,scores_full,rtol=2e-5,atol=2e-5)
        changed = (t.sort(-1).values!=top[:64].sort(-1).values).any(-1)
        r.record('batch_check',order_or_set=(t!=top[:64]).any(-1).sum().item(),
                 sets=changed.sum().item(),max_score_diff=(ss-scores_full).abs().max().item())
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
    pd.DataFrame(fc.T,columns=['P12']+ev.NAMES[6:]).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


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
    old = ev.load(SOURCE/'ssa-0.pt')
    torch.manual_seed(0)
    net = SharedSSA().cuda()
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
                assert metrics==LOG['ssa',0]['metrics']
            assert jac==1.0
            r.record('eval',step=n,metrics=metrics,jaccard=jac,alpha=net.alpha.item())
            torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')
            variation(net,cache,n)
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    np.testing.assert_array_equal(train.used[:,:,0]>=0,train.reference[:,:,0]>=0)
    with np.load(SOURCE/'sampling.npz') as reference:
        np.testing.assert_array_equal(train.used,reference['cells'])
        np.testing.assert_array_equal(train.which,reference['triples'])
    np.savez(r.OUT/'sampling.npz',cells=train.used,triples=train.which)
    r.record('trained',paired=int((train.which>=0).sum()),triple_count=len(set(train.which[train.which>=0])),
             train_seconds=elapsed,with_eval=r.now()-start,peak=r.peak())
    return net.eval().requires_grad_(False),cache


if __name__=='__main__':
    torch.manual_seed(0)
    ds,ids,triples=setup()
    assert (r.OUT/'windows.tsv').read_bytes()==(SOURCE/'windows.tsv').read_bytes()
    np.testing.assert_array_equal(ids,np.load(SOURCE/'cell_indices.npy'))
    model=r.frozen()
    net,cache=train(model,ds,ids,triples)
    audit(cache)
    del cache,ds
    torch.cuda.empty_cache()
    developmental(model,net)
