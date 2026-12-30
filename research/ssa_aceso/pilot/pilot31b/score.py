"""P31-B. Adapted from paper/fig4/scripts/f4h_eqtl_via_atac.py."""
import os,time,hashlib,json
from pathlib import Path
from types import MethodType
import numpy as np, pandas as pd, pysam, torch
from alphagenome_pytorch.attention import apply_rope
from pilot17.kernels import fused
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
        y=torch.cat([fused(q[i:i+1],k[i:i+1],v[i:i+1],attention_bias[i],dtype,8) for i in range(B)])
    self.calls+=1
    return self.final_norm(self.linear_embedding(y))

print(torch.__version__,torch.cuda.get_device_name(0),os.environ['SLURM_JOB_ID'])
assert 'L40S' in torch.cuda.get_device_name(0)
V=pd.read_csv('variants.tsv',sep='\t')
assert len(V)==V.variant_id.nunique()==128
inputs=np.load('inputs.npz')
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
for name in ['original','ssa']:
    if name=='ssa':
        for b in blocks:
            b['attn_bias'].forward=MethodType(compact,b['attn_bias'])
            b['mha'].forward=MethodType(mha,b['mha'])
            b['mha'].calls=0
    torch.cuda.empty_cache()
    score(rows[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]; Y=[]
    for i,r in enumerate(rows):
        t=time.perf_counter()
        Y.append(score(r))
        torch.cuda.synchronize()
        times.append(time.perf_counter()-t)
        if i%32==31: print(name,i+1,np.mean(times))
    Y=np.stack(Y)
    assert np.isfinite(Y).all()
    peak=torch.cuda.max_memory_allocated()/2**30
    print(name,'latency',np.mean(times),'GiB',peak)
    np.savez(name+'.npz',y=Y,seconds=times,peak=peak,reserved=torch.cuda.max_memory_reserved()/2**30)
    if name=='original':
        check=[fidelity(a,b) for a,b in [(archive[:,0],Y[:,0]),(archive[:,1],Y[:,1]),(delta(archive),delta(Y))]]
        print('archive r relative L2 maxabs',check,'exact',np.array_equal(archive,Y))
        assert all(r>.999 and err<.02 for r,err,_ in check[:2]) and check[2][0]>.95 and check[2][1]<.32,'Review archive discrepancy before SSA'
    else:
        assert all(b['mha'].calls==129 for b in blocks)
        print('all nine SSA verified')
