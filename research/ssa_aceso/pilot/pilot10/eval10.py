"""Fold-4-only replay of 15_eval_within_type and P7 paired routing swaps."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
import torch
from torch.nn import functional as F
import run as r
from pilot9 import Dense, MLP, load, scale
from adapter import SSA
from epione.models.aceso._predict import _window_onehot
from epione.models.scooby._prepare import FLANK

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['EPIONE_ROOT'])
TYPES = ['Cardiomyocytes','Endothelium','Erythroid1','Gut','Paraxial_mesoderm',
         'Pharyngeal_mesoderm','Spinal_cord','Surface_ectoderm']
STAGES = ['E8.0','E8.75']
NAMES = ['StageA','Contrast','P8','MLP','Dense','P7'] + [f'{k}{i}' for k in ('same','cross') for i in range(20)]


def panel():
    cells = pd.read_csv(ROOT/'gse205117/rna/cells.tsv.gz',sep='\t',index_col=0)
    emb = pd.read_parquet(ROOT/'gse205117/scgpt/stage1_ft160k_mixed/embedding.parquet').set_index('obs_names')
    rng = np.random.default_rng(0)
    groups = []
    for t in TYPES:
        for s in STAGES:
            ids = cells.index[(cells.celltype==t)&(cells['sample'].str.split('_').str[0]==s)].to_numpy()
            groups.append(np.sort(rng.choice(ids,min(200,len(ids)),replace=False)))
    z = torch.from_numpy(np.vstack(emb.loc[np.concatenate(groups),'embedding'].values).astype('float32')).cuda()
    size = list(map(len,groups))
    idx = np.arange(len(z))
    by = np.split(idx,np.cumsum(size)[:-1])
    # Preserve the original appended type means for the readout's batch layout.
    bars = torch.stack([z[np.r_[a,b]].mean(0) for a,b in zip(by[::2],by[1::2])])
    donors = np.tile(idx,(41,1))
    for i in range(20):
        rng = np.random.default_rng((0,i))
        for a,b in zip(by[::2],by[1::2]):
            n = min(len(a),len(b))//2*2
            x,y = [rng.permutation(g)[:n] for g in (a,b)]
            for g in (x,y):
                donors[1+i,g] = g.reshape(-1,2)[:,::-1].ravel()
            donors[21+i,x],donors[21+i,y] = y,x
    labels = np.repeat(np.arange(16),size)
    assert np.all(labels[donors]//2==labels//2)
    assert np.all(labels[donors[1:21]]==labels)
    assert np.array_equal(labels[donors[21:]]!=labels,donors[1:21]!=idx)
    for d in donors:
        assert np.array_equal(d[d],idx)
    r.record('cells',sizes=size,paired=int((donors[1]!=idx).sum()),total=len(idx))
    return torch.cat([z,bars]),size,torch.as_tensor(donors,device='cuda')


def adapters():
    nets = [SSA(film=True),SSA(film=True),MLP(),Dense()]
    for net,file in zip(nets,['56637761/ssa','56661118/ssa','56675546/MLP','56675546/Dense']):
        net.load_state_dict(load(HERE.parent/f'run-{file}-1000.pt'))
        net.requires_grad_(False).eval().cuda()
        net.query_scale = scale
    nets[1].dna_only=True
    return nets


def heads(p):
    return p.unflatten(-1,(4,16))


def route(net,h,z,w,donors,check):
    # All donors refer to the same genomic block and orientation as their recipient.
    x = h[0].T.float().reshape(96,64,1536)
    q = heads(net.combine(net.local(x.mean(1))[None],net.cell(z)[:,None],z))*.25
    k,v = heads(net.key(x)),heads(net.value(x))
    pool = net.pool(x).softmax(1).unsqueeze(-1)
    score = torch.einsum('cbhd,ghd->cbhg',q,(pool*k).sum(1))
    gist = torch.einsum('cbhg,ghd->cbhd',score.softmax(-1),(pool*v).sum(1))
    top = score.mean(2).topk(4).indices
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
        assert torch.equal(t,top[:64])
        for i in [0,1,21]:
            idx = ids[i,:64*96].reshape(64,96,4)
            l = torch.einsum('cbhd,cbthd->cbht',q[:64],k[idx].flatten(2,3))
            a = torch.einsum('cbht,cbthd->cbhd',l.softmax(-1),v[idx].flatten(2,3))
            update = net.alpha*net.out((gist[:64]+a).flatten(2))
            ref = (update*w[:64,None]).sum(-1)
            if not i:
                torch.testing.assert_close(u,update,atol=1e-5,rtol=1e-4)
            error = (delta[i,:64]-ref).abs().max().item()
            assert error < 2e-5
            r.record('direct_check',condition=i,max_abs=error)
    return delta


def weights(model,z):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return [model.forward_cell_embs_only(t[None]) for t in z.split(2048)]


def strand(model,params,x,n):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h = model.forward_seq_to_emb(torch.from_numpy(x)[None].permute(0,2,1).cuda())
        logits = torch.cat([r.batch_conv(h,w.to(h.dtype),b.to(h.dtype))[0] for w,b in params],0)
        pred = F.softplus(logits).float()
    return h,logits[:n].float(),pred[:n]


def one(x,models,params,nets,z,w,donors,check):
    h,base,orig = strand(models[0],params[0],x,len(z))
    contrast = strand(models[1],params[1],x,len(z))[2]
    deltas = []
    for net in nets[1:]:
        u,_ = net(h,z[:1][None])
        deltas.append(w@u[0].T)
    if check:
        u,t = nets[1](h,z[:64][None])
        assert torch.equal(t,t[:1].expand_as(t))
        r.record('p8',max_cell_difference=(u-u[:1]).abs().max().item())
    swap = route(nets[0],h,z,w,donors,check)
    return orig,contrast,base,torch.cat([torch.stack(deltas),swap])


def predictions(result):
    orig,contrast,base,delta = result
    yield torch.stack([orig,contrast])
    for d in delta.split(2):
        yield F.softplus(base[None]+d.repeat_interleave(64,-1))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    peaks = pd.read_csv(HERE/'peaks.tsv',sep='\t')
    wins = pd.read_csv(HERE/'windows.bed',sep='\t',names=['chrom','start','end','fold'])
    assert set(wins.fold)==set(peaks.fold)=={'fold4'} and len(peaks)==1228
    by = {c:g for c,g in wins.groupby('chrom')}
    peaks['wi'] = [by[c].index[by[c].start.searchsorted(s,side='right')-1] for c,s in zip(peaks.chrom,peaks.start)]
    assert len(set(peaks.wi))==610
    z,sizes,donors = panel()
    n = sum(sizes)
    model = r.frozen()
    contrast = r.frozen()
    ck = torch.load(r.CK.parent/'decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt',map_location='cpu',weights_only=False)
    assert ck['step']==4000 and len(ck['model'])==156
    assert ck['model'].keys()==torch.load(r.CK,map_location='cpu',weights_only=False)['model'].keys()
    assert not contrast.load_state_dict(ck['model'],strict=False).unexpected_keys
    models = [model,contrast]
    params = [weights(m,z) for m in models]
    w = torch.cat([p[0][0,:,:,0].float() for p in params[0]])[:n]
    z = z[:n]
    nets = adapters()
    fa = pysam.FastaFile(str(ROOT/'genome/mm10/mm10.fa'))
    group = torch.repeat_interleave(torch.arange(16),torch.tensor(sizes)).cuda()
    mat = F.one_hot(group,16).float()
    mat /= mat.sum(0)
    sums = torch.zeros(46,16,device='cuda',dtype=torch.float64)
    acc = torch.zeros(46,len(peaks),2,device='cuda')
    sq = torch.zeros(41,device='cuda',dtype=torch.float64)
    max_block = torch.zeros((),device='cuda')
    for j,(wi,vv) in enumerate(peaks.groupby('wi')):
        window = wins.loc[wi]
        assert (vv.start>=window.start).all() and (vv.end<=window.end).all()
        x = _window_onehot(fa,window.chrom,int(window.start),int(window.end),FLANK)
        seq = torch.tensor((x[FLANK:FLANK+196608].sum(1)>0).reshape(6144,32).mean(1),device='cuda',dtype=torch.float32)
        results = [one(xs,models,params,nets,z,w,donors,j==0) for xs in (x,x[::-1,::-1].copy())]
        for res in results:
            correction = res[-1][3].repeat_interleave(64,-1).view(n,96,64)
            max_block = torch.maximum(max_block,(correction.amax(2)-correction.amin(2)).abs().max())
        slices = [(a.Index,TYPES.index(a.celltype)*2,(a.start-window.start)//32,(a.end-1-window.start)//32+1) for a in vv.itertuples()]
        for i,(l,b) in enumerate(zip(*map(predictions,results))):
            pos = 2*i
            p = ((l+b.flip(-1))*.5).clamp_min_(1e-8)*seq
            sums[pos:pos+2] += p.sum(-1)@mat
            for ix,g,lo,hi in slices:
                acc[pos:pos+2,ix] = p[:,:,lo:hi].sum(-1)@mat[:,g:g+2]
            if pos==4:
                ref = p[1].clone()
                sq[0] += ref.square().sum()
            if pos>=6:
                sq[pos-5:pos-3] += (p-ref).square().sum((1,2))
        del results
        if j in (0,4) or (j+1)%50==0 or j==609:
            r.record('progress',windows=j+1,peak=r.peak(),block_range=max_block.item())
            np.savez(r.OUT/'totals.npz',windows=j+1,sums=sums.cpu().numpy(),acc=acc.cpu().numpy(),sq=sq.cpu().numpy())
    ids = np.array([2*TYPES.index(t) for t in peaks.celltype])
    A = acc.cpu().numpy()
    S = sums.cpu().numpy()
    fc = np.log2((A[:,:,1]/S[:,ids+1]+1e-12)/(A[:,:,0]/S[:,ids]+1e-12))
    assert np.isfinite(fc).all() and max_block.item()==0
    frame = pd.DataFrame(fc.T,columns=NAMES)
    frame.to_csv(r.OUT/'fc.tsv',sep='\t',index=False)
    r.record('done',windows=610,peak=r.peak(),block_range=max_block.item())


if __name__=='__main__':
    main()
