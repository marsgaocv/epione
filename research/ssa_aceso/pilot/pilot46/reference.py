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
from epione.models import aceso
path=Path(os.environ['ACESO_WEIGHTS'])/'aceso_sparse/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt'
assert hashlib.md5(path.read_bytes()).hexdigest()=='4d8d707380e201ef92e5336fe352a3ac'
ck=torch.load(path,map_location='cpu',weights_only=False)
model=aceso.build_decoder(512,device='cuda',backbone='alphagenome',checkpoint=os.environ['ACESO_AG_WEIGHTS'])
assert ck['step']==4000 and len(ck['model'])==156
assert set(ck['model'])=={n for n,p in model.named_parameters() if p.requires_grad}
assert not model.load_state_dict(ck['model'],strict=False).unexpected_keys
model.requires_grad_(False).eval()
blocks=model.ag.tower.blocks
assert len(blocks)==9 and model._org(1,'cpu').item()==1
fa=pysam.FastaFile(os.environ['EPIONE_ROOT']+'/genome/mm10/mm10.fa')
lo,hi=2040,2056
config='C'
checked=[];changed=[]
