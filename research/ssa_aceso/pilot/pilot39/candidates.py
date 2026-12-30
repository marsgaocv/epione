"""P39. Adapted from paper/fig4/scripts/f4h_eqtl_via_atac.py."""
import os,time,hashlib,json
from pathlib import Path
from types import MethodType
import numpy as np, pandas as pd, pysam, torch
from alphagenome_pytorch.attention import apply_rope
import math
from pilot17.kernels import _att
swaps=[None,(8,9),(8,10),(7,9)]
def fused(q,k,v,b,dtype,keep,final):
    n=q.shape[1]
    chunks=n//64
    assert b.shape==(8,n//16,n//16) and b.is_contiguous()
    q,k,v=[x.bfloat16().contiguous() for x in (q,k,v)]
    if keep<chunks:
        # Pool post-RoPE keys and queries. Rank by mean query/key and bias
        # per chunk. Softcap is monotone so it does not affect this ranking.
        gk=k.reshape(chunks,64,128).mean(1)
        gv=v.reshape(chunks,64,192).mean(1)
        gq=q.reshape(chunks,64,8,128).mean(1).transpose(0,1)
        gb=b.reshape(8,n//16,chunks,4).mean(-1)
        scores=(gq@gk.T).float()/math.sqrt(128.)+gb.reshape(8,chunks,4,chunks).mean(2)
        ids=scores.topk(keep,dim=-1,sorted=False).indices.contiguous()
        if candidate and final:
            original_ids=ids
            out_rank,in_rank=swaps[candidate]
            # Replace one selected slot with a previously unselected raw block.
            kept=scores.gather(-1,ids)
            slot=kept.argsort(dim=-1,descending=True,stable=True)[...,out_rank-1:out_rank]
            outside=scores.scatter(-1,ids,-torch.inf)
            incoming=outside.topk(2,dim=-1).indices[...,in_rank-9:in_rank-8]
            ids=ids.scatter(-1,slot,incoming).contiguous()
            changed.append((ids!=scores.topk(keep,dim=-1,sorted=False).indices).sum(-1).eq(1).all())
        mask=torch.ones_like(scores,dtype=torch.uint8,memory_format=torch.contiguous_format).scatter_(-1,ids,0)
    else:
        ids=gk=gv=gb=mask=None
    checked.append((mask.sum(-1)==56).all())
    out=torch.empty((1,n,1536),device=q.device,dtype=dtype)
    _att[(8,chunks)](q,k,v,b,ids,gk,gv,gb,mask,out,n,keep,num_warps=4,num_stages=1)
    if candidate and final and config=="C":
        original_mask=torch.ones_like(mask).scatter_(-1,original_ids,0)
        baseline=torch.empty_like(out)
        _att[(8,chunks)](q,k,v,b,original_ids,gk,gv,gb,original_mask,baseline,n,keep,num_warps=4,num_stages=1)
        baseline[:,lo:hi].copy_(out[:,lo:hi])
        return baseline
    return out
from epione.models.aceso._predict import _window_onehot
from epione.models.aceso._v2_decoder import make_model

def compact(self,x):
    return self.proj(torch.nn.functional.gelu(self.norm(x))).permute(0,3,1,2).contiguous()

def mha(self,x,attention_bias,compute_dtype=None):
    B,S,_=x.shape
    assert (B,S)==(2,4096) and attention_bias.shape==(2,8,256,256)
    dtype=compute_dtype or x.dtype
    h=self.norm(x.to(dtype))
    q=apply_rope(self.norm_q(self.q_proj(h).view(B,S,8,128)),inplace=True)
    k=apply_rope(self.norm_k(self.k_proj(h).view(B,S,1,128)),inplace=True)
    v=self.norm_v(self.v_proj(h).view(B,S,1,192))
    with torch.autocast('cuda',enabled=False):
        y=torch.cat([fused(q[i:i+1],k[i:i+1],v[i:i+1],attention_bias[i],dtype,8,self is blocks[-1]["mha"]) for i in range(B)])
    self.calls+=1
    return self.final_norm(self.linear_embedding(y))

print(torch.__version__,torch.cuda.get_device_name(0),os.environ['SLURM_JOB_ID'])
assert 'L40S' in torch.cuda.get_device_name(0)
V=pd.read_csv('../pilot31b/variants.tsv',sep='\t')
assert len(V)==V.variant_id.nunique()==128
inputs=np.load('../pilot31b/inputs.npz')
archive=inputs['archive']
fa=pysam.FastaFile(os.environ['ACESO_EXTERNAL']+'/genome/hg38/hg38.fa')
path=Path(os.environ['ACESO_WEIGHTS'])/'aceso_embryo/decoder_stageB_s2_C.final_step7937.pt'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='e3bc6f3542da876433cfda1f5fa08faa3de4e676ef1677601313b04cce8c76f5'
ck=torch.load(path,map_location='cpu',weights_only=False)
assert ck['step']==7937 and ck['z_dim']==516
model=make_model(516,'cuda',0,ckpt=os.environ['ACESO_AG_WEIGHTS'],train=False).eval()
miss,extra=model.load_state_dict(ck['model'],strict=False)
tags=['lora','locon','cell_state_to_conv','cell_state_to_gene']
print('checkpoint',ck['step'],len(ck['model']),len(miss),extra[:4])
assert not extra and not any(t in k.lower() for k in miss for t in tags)
assert [sum(t in k.lower() for k in ck['model']) for t in tags]==[72,76,8,8]
blocks=model.ag.tower.blocks
assert len(blocks)==9 and model.organism==0
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    p=model.forward_cell_embs_only(torch.as_tensor(inputs['z'],device='cuda')[None])

@torch.no_grad()
def score(r):
    pos=int(r.gpos)
    start=(pos-98304)//32*32
    x0=_window_onehot(fa,r.Chromosome,start,start+196608,163840)
    off=163840+pos-start
    global lo,hi
    lo,hi=(off-1024)//128,(off+1024+127)//128
    assert hi-lo in (16,17) and 0<lo<hi<4096
    assert x0.shape==(524288,4) and x0[off,'ACGT'.index(r.Ref)]==1
    bins=np.arange(max(0,(pos-1024-start)//32),min(6144,(pos+1024-start+31)//32))
    xs=[]
    for base in (r.Ref,r.Alt):
        x=x0.copy(); x[off]=0; x[off,'ACGT'.index(base)]=1; xs.append(x)
    y=np.empty((2,51),np.float32)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        e=model.forward_seq_to_emb(torch.as_tensor(np.stack(xs),device='cuda').permute(0,2,1))
        assert e.shape==(2,1536,6144)
        for al in (0,1):
            out=model.forward_convs_on_emb(e[al:al+1],*p,bins_to_predict=bins).float()[0]
            y[al]=out.clamp_min(0).sum(0).cpu().numpy().reshape(51,64).mean(1)
    return y

def delta(y): return np.log2((y[:,1]+1e-4)/(y[:,0]+1e-4))
def fidelity(a,b):
    a,b=a.astype(float).ravel(),b.astype(float).ravel()
    return [np.corrcoef(a,b)[0,1],np.linalg.norm(b-a)/np.linalg.norm(a),np.max(abs(a-b))]
rows=list(V.itertuples())
base=np.load('../pilot31b/matched.npz')
assert np.array_equal(base['variant_id'],V.variant_id)
np.testing.assert_array_equal(archive,base['archive'])
for b in blocks:
    b['attn_bias'].forward=MethodType(compact,b['attn_bias'])
    b['mha'].forward=MethodType(mha,b['mha'])
ref=np.load('../pilot32/candidates.npz')
for name in ['variant_id','states','alleles','original']:
    np.testing.assert_array_equal(ref[name],base[name])
Ys=[]; times=[]; names=[]
for config,candidate in [('BC',0)]+[(cfg,k) for cfg in 'BC' for k in range(1,4)]:
    for b in blocks:b['mha'].calls=0
    checked=[];changed=[]
    torch.cuda.empty_cache()
    score(rows[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    Y=[]; seconds=[]
    for i,r in enumerate(rows):
        t=time.perf_counter()
        Y.append(score(r))
        torch.cuda.synchronize()
        seconds.append(time.perf_counter()-t)
        if i%32==31: print(config,candidate,i+1,np.mean(seconds))
    assert len(checked)==129*9*2 and torch.stack(checked).all()
    assert len(changed)==(258 if candidate else 0)
    if candidate: assert torch.stack(changed).all()
    assert all(b['mha'].calls==129 for b in blocks)
    Y=np.stack(Y)
    assert np.isfinite(Y).all()
    if candidate==0:
        np.testing.assert_array_equal(ref['y'][0],Y)
        print('P32 C0 exact',Y.shape)
    print('verified',config,candidate,swaps[candidate],'GiB',torch.cuda.max_memory_allocated()/2**30)
    names.append(config+str(candidate)); Ys.append(Y); times.append(seconds)
    np.savez_compressed('candidates.npz',names=names,y=Ys,seconds=times,variant_id=base['variant_id'],states=base['states'],alleles=base['alleles'],original=base['original'])
