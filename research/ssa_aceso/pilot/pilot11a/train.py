"""Pilot 11-A. Reuse the Pilot 7 panel, architecture and optimization settings."""
import json
import numpy as np
import pandas as pd
import torch
import run as r
import data
from adapter import SSA, readout
from optimizer_p6 import adamw
from pilot10 import eval10 as ev

P7 = r.OUT.parent/'run-56637761'
LOG = {(e['event'],e.get('step')):e for e in map(json.loads,(P7/'metrics.jsonl').read_text().splitlines())}

# Copied verbatim from GSE205117 scooby/train_aceso_decoder_axes.py.
def within_kl(out, y, half, pool):
    """KL(observed split || predicted split) per insertion between the late (half 1) and early (half 0) metacells;
    out / y [1, bins, cells]; each half's prediction rescaled to its observed window total (depth-free)."""
    P = out[0].float(); T = y[0].float()
    h = half.to(P.device)
    pe = P[:, h == 0].sum(1).reshape(-1, pool).sum(1); pl = P[:, h == 1].sum(1).reshape(-1, pool).sum(1)
    te = T[:, h == 0].sum(1).reshape(-1, pool).sum(1); tl = T[:, h == 1].sum(1).reshape(-1, pool).sum(1)
    n = te + tl
    if n.sum() <= 0:
        return out.sum() * 0
    mue = pe * (te.sum() / pe.sum().clamp_min(1e-8)); mul = pl * (tl.sum() / pl.sum().clamp_min(1e-8))
    p = (mul / (mul + mue).clamp_min(1e-12)).clamp(1e-6, 1 - 1e-6)
    q = (tl / n.clamp_min(1e-12)).clamp(1e-6, 1 - 1e-6)
    kl = tl * (q.log() - p.log()) + te * ((1 - q).log() - (1 - p).log())
    return kl.sum() / n.sum()


def setup():
    # Use only the frozen training and validation manifest. Never open the full fold BED.
    frame = pd.read_csv(P7/'windows.tsv',sep='\t')
    assert len(frame)==320 and set(frame.fold[:256]) <= {'fold0','fold1','fold2','fold5','fold6','fold7'}
    assert set(frame.fold[256:])=={'fold4'}
    frame.to_csv(r.OUT/'windows.tsv',sep='\t',index=False)
    emb = pd.read_parquet(data.R/'scgpt/stage1_ft160k_mixed/embedding.parquet')
    cells = pd.read_csv(data.R/'rna/cells.tsv.gz',sep='\t',index_col=0)
    cells = cells.loc[[c for c in emb.obs_names if c in cells.index]].sort_values('sample',kind='stable')
    states = np.vstack(emb.set_index('obs_names').loc[cells.index,'embedding'].values).astype('float32')
    assert states.shape==(43123,512)
    ds = data.sb.ScoobyATACDataset(data.MouseReader(cells),data.ROOT/'genome/mm10/mm10.fa',frame,states,
        neighbors=data.sp.csr_matrix((len(cells),len(cells)),dtype=np.float32),
        cell_sample_size=64,seed=0,shift_aug=0,rc_aug=False)
    ids = np.load(P7/'cell_indices.npy')
    np.testing.assert_array_equal(ids,np.stack([ds._get_rng(i).choice(len(cells),64) for i in range(320)]))
    np.save(r.OUT/'cell_indices.npy',ids)
    types = cells.celltype.astype(str).to_numpy()
    stages = cells['sample'].str.split('_').str[0].str.lstrip('E').to_numpy()
    idx = pd.DataFrame(dict(t=types,s=stages)).groupby(['t','s']).indices
    triples = []
    for t in sorted(set(types)):
        st = sorted([s for (tt,s),ix in idx.items() if t==tt and len(ix)>=32],key=float)
        triples.extend((idx[t,x],idx[t,y]) for i,x in enumerate(st) for y in st[i+1:])
    assert len(triples)==127
    return ds,ids,triples


class StageCells(r.EpochCells):
    def prepare(self,triples):
        self.triples = triples
        self.which = np.full((32,256),-1,dtype=int)
        self.reference = np.load(P7/'training_cells.npy')

    @torch.no_grad()
    def __getitem__(self,i):
        # Retain the official 7919 sampler stream, adding P7's epoch dimension.
        sel = np.random.default_rng((0,self.epoch,int(i),7919))
        if sel.random()>=.5:
            item = super().__getitem__(i)
            np.testing.assert_array_equal(self.used[self.epoch,i],self.reference[self.epoch,i])
            return item,False
        k = sel.integers(len(self.triples))
        a,b = self.triples[k]
        cells = np.r_[sel.choice(a,32,replace=False),sel.choice(b,32,replace=False)]
        assert np.unique(cells).size==64
        self.used[self.epoch,i] = cells
        self.which[self.epoch,i] = k
        h = self.cache[i][0].cuda()
        z = torch.from_numpy(self.ds.embedding[cells])[None].cuda()
        y = torch.from_numpy(self.targets[i][cells].toarray().T.copy())[None].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            w,bias = self.model.forward_cell_embs_only(z)
            logits = r.batch_conv(h,w.to(h.dtype),bias.to(h.dtype))
            base = self.model.forward_convs_on_emb(h,w,bias).float()
        return (h,z,w,logits,y,base),True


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
    old = ev.load(P7/'ssa-0.pt')
    torch.manual_seed(0)
    net = SSA(film=True).cuda()
    net.query_scale = LOG['FiLM',None]['scale']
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
                u,_ = net(h,z)
                p = readout(logits,w,u)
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
            metrics,jac = r.evaluate(cache,net,frozen if not n else None)
            if not n:
                assert metrics==LOG['ssa',0]['metrics'] and jac==LOG['ssa',0]['jaccard']
            r.record('eval',step=n,metrics=metrics,jaccard=jac,alpha=net.alpha.item())
            torch.save(net.state_dict(),r.OUT/f'ssa-{n}.pt')
    assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
    np.testing.assert_array_equal(train.used[:,:,0]>=0,train.reference[:,:,0]>=0)
    np.savez(r.OUT/'sampling.npz',cells=train.used,triples=train.which)
    r.record('trained',paired=int((train.which>=0).sum()),triple_count=len(set(train.which[train.which>=0])),
             train_seconds=elapsed,with_eval=r.now()-start,peak=r.peak())
    return net.eval().requires_grad_(False),cache


@torch.no_grad()
def axis_validation(ds,ids,cache):
    model = r.frozen()
    ck = torch.load(r.CK.parent/'decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt',map_location='cpu',weights_only=False)
    assert ck['step']==4000 and len(ck['model'])==156
    assert not model.load_state_dict(ck['model'],strict=False).unexpected_keys
    ds.reader.capture = False
    # Only replace the validation portion. Discard the unused train metric.
    for i in range(256,320):
        item = r.extract(model,ds,ids,i)
        assert torch.equal(item[1],cache[i][1]) and torch.equal(item[4],cache[i][4])
        cache[i] = item
    metrics,_ = r.evaluate(cache)
    metrics.pop('train_loss')
    r.record('axis',metrics=metrics)


from pilot10.eval10 import heads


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
    proj = heads(w @ net.out.weight)[:,None]
    fixed = (gist*proj).sum((-1,-2))
    c = len(z)
    ids = top[donors].reshape(41,c*96,4)
    # Calculate each requested recipient/block/chunk once. Recombine its conditional
    # value with log partition weights to recover a single softmax over 256 tokens.
    mask = torch.zeros(c*96,96,dtype=torch.bool,device='cuda')
    mask.scatter_(1,ids.permute(1,0,2).reshape(c*96,-1),True)
    chunks,rows = mask.T.nonzero(as_tuple=True)
    counts = mask.sum(0).tolist()
    lookup = torch.empty((c*96*96,4,2),device='cuda')
    flat = q.flatten(0,1)
    for j,rr in enumerate(rows.split(counts)):
        if not len(rr):
            continue
        logits = torch.bmm(flat[rr].transpose(0,1),k[j].permute(1,2,0))
        val = torch.bmm(logits.softmax(-1),v[j].transpose(0,1)).transpose(0,1)
        dot = (val*proj[rr//96,0]).sum(-1)
        lookup[rr*96+j] = torch.stack([logits.logsumexp(-1).T,dot],-1)
    offsets = torch.arange(c*96,device='cuda')[:,None]*96
    out = []
    for ix in ids.split(2):
        logz,dot = lookup[ix+offsets].unbind(-1)
        raw = (logz.softmax(2)*dot).sum((2,3)).view(-1,c,96)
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
            ref = (update*w[:64,None]).sum(-1)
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
            strands.append((base,route(net,h,z,w,donors,j==0)))
        slices = [(a.Index,ev.TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
        for pos in [0,*range(1,41,2)]:
            sl = slice(pos,1 if pos==0 else pos+2)
            l,b = [ev.F.softplus(base[None]+d[sl].repeat_interleave(64,-1)) for base,d in strands]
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
    pd.DataFrame(fc.T,columns=['P11A']+ev.NAMES[6:]).to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',developmental_s=r.now()-start,peak=r.peak(),gpu_hours=r.now()/3600)


if __name__=='__main__':
    torch.manual_seed(0)
    ds,ids,triples = setup()
    model = r.frozen()
    r.record('config',gpu=torch.cuda.get_device_name(),seed=0,steps=r.STEPS,accum=8,
             weight=1.,frac=.5,pool=32,stage_only=True,lr=1e-4,clip=1.,eps=[1e-8,1e-12])
    net,cache = train(model,ds,ids,triples)
    axis_validation(ds,ids,cache)
    del cache,ds
    torch.cuda.empty_cache()
    developmental(model,net)
