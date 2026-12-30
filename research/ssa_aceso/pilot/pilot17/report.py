"""Reduce per-window measurements without pooling synthetic and real cases."""
from pathlib import Path
import sys,json
from statistics import mean
import csv

out=Path(sys.argv[1])
here=Path(__file__).resolve().parent
events=list(map(json.loads,(out/'metrics.jsonl').read_text().splitlines()))
assert events[-1]['event']=='done'
cases=[e for e in events if e['event']=='case']
real=[e for e in cases if e['kind']=='real']
assert {(e['layer'],e['window']) for e in real}=={(l,w) for l in range(1,10) for w in range(64)}
methods=['original','fused','ssa16','ssa8','ssa4','ssa2']
labels=['Original','Fused dense','SSA 6.25%','SSA 12.5%','SSA 25%','SSA 50%']
def row(*vals):
    print('| '+' | '.join(map(str,vals))+' |')
def table(title,*cols):
    print('\n## '+title+'\n')
    row(*cols)
    row(*['---']*len(cols))
def metric(data,m,k='ms',agg=mean):
    return agg(e['methods'][m][k] for e in data)
def bias(data,b,k='ms',agg=mean):
    return agg(e[b][k] for e in data)

prior=json.loads((here.parent/'pilot16/events.json').read_text())
t0=mean(x['total'] for x in prior if x['mode']=='plain')
seg=[x for x in prior if x['mode']=='segments']
dense=mean(x['dense'] for x in seg)
bias16=mean(x['bias'] for x in seg)
ref=metric(real,'original')
print(f"""# Pilot 17 | {out.name}

Mouse ACESO step 14,500, one L40S, BF16 tensor-core products and FP32 score operations. The original forward pass supplied post-RoPE Q and K, normalized V and the bias for all nine layers in each of the 64 fixed fold-4 windows. Original offline attention matched the projection input bit for bit on all 576 real cases. The checkpoint fingerprint was unchanged.

All latencies are per layer. Three warmups precede each timed group. CUDA events time 32 repeats per real case and 12 repeats per synthetic case. Mean errors and cosine similarities use the flattened pre-output-projection tensor, computed separately per case. Incremental allocated memory is the maximum above resident inputs during that stage, including the result. Bias storage is reported separately.

The tiled dense and sparse kernels recompute scores for a second pass, using a fixed softmax shift of 5 for bounded logits and BF16 normalized weights for AV. All paths use 1/sqrt(128), additive bias and 5 tanh(x/5). Each compact bias element represents the exact 16 by 16 repeat in the original. The compressed form is checked on every call. Dense attention bias expansion is avoided by both tiled kernels.

SSA routes each 64-query block per head using mean post-RoPE Q and K and mean bias. It gathers selected raw K and V inside the kernel. Unselected chunks contribute a single mean K and V each, mean key-side bias per query tile, and a multiplicity factor of 64 after soft-capping. This approximates within-chunk variation. Pooling, routing, masking and indexed loads are included. Sparsity labels are fractions of raw tokens retained, excluding gist work. No full-resolution sparse score matrix is created.
""")
table('Real 4,096-token activations','Method','Core ms','With bias ms','Core peak MiB','Relative L2','Cosine','Core speedup','Estimated pipeline ms','Speedup')
for m,label in zip(methods,labels):
    ms=metric(real,m)
    bias_ms=bias(real,'expanded' if m=='original' else 'compact')
    est=t0-dense-bias16+dense*ms/ref+bias16*bias_ms/bias(real,'expanded')
    row(label,f'{ms:.5f}',f'{ms+bias_ms:.5f}',f'{metric(real,m,"peak_mib",max):.3f}',f'{metric(real,m,"rel"):.8f}',f'{metric(real,m,"cos"):.9f}',f'{ref/ms:.3f}',f'{est:.3f}',f'{t0/est:.5f}')
print(f"""\nPilot 16 measured {t0:.3f} ms end to end, {dense:.3f} ms for the nine attention cores and {bias16:.3f} ms for their bias modules. Estimates scale those two terms by their respective offline time ratios. Other work including pair updates stays fixed. Layerwise errors use original inputs at every layer. No full-model replacement was run.""")
table('Fused numerical check','Panel','Passed','Max relative L2','Min cosine','Max absolute difference')
synth=[e for e in cases if e['kind']=='synthetic']
for name,data in [('Real',real),('Synthetic',synth)]:
    if data:
        row(name,f"{sum(e['methods']['fused']['passed'] for e in data)}/{len(data)}",metric(data,'fused','rel',max),metric(data,'fused','cos',min),metric(data,'fused','max_abs',max))
print('\nAcceptance requires relative L2 at most 0.01 and cosine at least 0.9999 for each case.')
for k,title in [('rel','Relative L2'),('cos','Cosine'),('ms','Core latency in ms'),('peak_mib','Maximum incremental MiB')]:
    table(title+' by real layer','Layer',*labels)
    for l in range(1,10):
        group=[e for e in real if e['layer']==l]
        row(l,*[f'{metric(group,m,k,max if k=="peak_mib" else mean):.8f}' for m in methods])
groups=[(n,[e for e in synth if e['n']==n]) for n in (1024,2048,4096,8192,16384)]
print('\nSynthetic inputs use Gaussian projections with layer 5 normalization and rotary encoding, plus random pair features passed through its bias module. These are scaling checks only.')
for k,title in [('ms','Core ms'),('peak_mib','Maximum incremental MiB'),('rel','Relative L2'),('cos','Cosine')]:
    table('Synthetic scaling, '+title,'Tokens','Cases',*labels)
    for n,g in groups:
        if g:
            row(n,len(g),*[f'{metric(g,m,k,max if k=="peak_mib" else mean):.7f}' for m in methods])
table('Bias only, including normalization and projection','Input','Expanded ms','Compact ms','Expanded MiB','Compact MiB','Expanded peak MiB','Compact peak MiB')
for n,g in [('Real',real)]+groups:
    if g:
        row(n,*[f'{bias(g,b,k,mean if k=="ms" else max):.5f}' for k in ['ms','storage_mib','peak_mib'] for b in ['expanded','compact']])
with (here/'cases.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['kind','tokens','window','layer','method','core_ms','peak_mib','rel_l2','cos','max_abs','bias_ms','bias_storage_mib','bias_peak_mib'])
    for e in cases:
        for m in methods:
            x=e['methods'][m]
            b=e['expanded' if m=='original' else 'compact']
            w.writerow([e['kind'],e['n'],e['window'],e['layer'],m,x['ms'],x['peak_mib'],x['rel'],x['cos'],x['max_abs'],b['ms'],b['storage_mib'],b['peak_mib']])
