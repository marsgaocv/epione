from pathlib import Path
import csv
def read(name):
    return list(csv.DictReader(open(name+'.csv')))
def row(*v):
    print('| '+' | '.join(map(str,v))+' |')
def header(*v):
    print()
    row(*v)
    row(*['---']*len(v))
def table():
    header('Arm','Forward incl. I/O (s)','Backward (s)','Batch ± SD (s)','Peak GiB','GPU-h / 1k')
    for r in read('summary'):
        row(r['arm'],*[f"{float(r[k])/1000:.3f}" for k in ['forward_incl_IO_ms','backward_ms']],
            f"{float(r['wall_ms'])/1000:.3f} ± {float(r['sd_ms'])/1000:.3f}",f"{float(r['peak_GiB']):.3f}",f"{float(r['GPU_h_per_1k']):.3f}")
    print('\n### Forward / backward milliseconds per batch')
    d={r['component']:r for r in read('components')}
    arms=['DO','DF','SO','SF']
    header('Component',*arms)
    for label,names in [('Attention including replay','core rebuild stats dq_db dk_dv gist_kv prepare reduce'),('Route and pool','route pool reroute repool'),('Bias projection','bias'),('QKV','qkv'),('LoRA linear branches','lora'),('Other MHA','mha_other'),('FFN','ffn'),('Pair updates','pair'),('CNN decoder','decoder'),('Readout','readout'),('Loss','loss'),('Cache I/O','cache'),('Target and cell loading','data')]:
        def val(arm,phase):
            return sum(float(d.get(phase+'_'+n,{}).get(arm+'_ms',0)) for n in names.split())
        row(label,*[f"{val(a,'f'):.1f} / {val(a,'b'):.1f}" for a in arms])
    print('\n### Attention backward detail in milliseconds')
    header('Component',*arms)
    for k in ('b_core','b_rebuild','b_stats','b_dq_db','b_dk_dv','b_gist_kv','b_prepare','b_reduce','b_reroute','b_repool'):
        row(k,*[f"{float(d[k][a+'_ms']):.2f}" for a in arms])
    print('\nThe b_core row includes activation checkpoint replay and remaining backward dispatch. In original arms it also contains the gradient computation through the reconstructed head graphs. Fused arms compute these gradients in the separate Triton rows. Zero b_rebuild in fused arms means no separate eager reconstruction. They recompute scores inside the statistics and derivative kernels.')
    print('\n## Verification\n\nEach entry is relative L2 in percent / maximum absolute error. The LoRA row concatenates 72 tensors. Individual tensors are in errors.csv.')
    checks=read('errors')
    header('Tensor','Dense vs P29','Dense vs reference','SSA vs P29','SSA vs reference')
    for k in ('output','dQ','dK','dV','dBias','LoRA'):
        row(k,*[f"{float(r['relative_L2'])*100:.5f}% / {float(r['max_abs']):.4g}" for r in checks if r['tensor']==k])
if __name__=='__main__':table()
