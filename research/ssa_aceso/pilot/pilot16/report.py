"""Summarize disjoint CUDA intervals and allocator readings for one run."""
import json,sys
from pathlib import Path
from statistics import mean,stdev,median
from collections import defaultdict

out=Path(sys.argv[1])
def load(name):
    return json.loads((out/name).read_text())
def row(*cols):
    print('| '+' | '.join(map(str,cols))+' |')
def table(title,*cols):
    print('\n## '+title+'\n')
    row(*cols)
    row(*['---']*len(cols))
events=load('events.json')
mem=load('memory.json')
plain=[s for s in events if s['mode']=='plain']
seg=[s for s in events if s['mode']=='segments']
assert len(plain)==len(seg)==384 and len(mem)==64
t=mean(s['total'] for s in plain)
ts=mean(s['total'] for s in seg)
labels={'encoder':'CNN encoder','tower':'Transformer subtotal','qkv':'QKV projections','dense':'Dense sequence attention',
        'output_proj':'Output projection','pair':'Pair update','bias':'Bias construction','ffn':'FFN','other':'Other tower',
        'decoder':'CNN decoder','embedding128':'128 bp embedding','embedding1_pool':'1 bp embedding + 32 bp pooling','readout':'Cell readout','total':'Full pipeline'}
tower=list(labels)[2:9]
sizes=defaultdict(list)
for window in mem:
    for x in window:
        sizes[x['name']].append(x)
    for key,group in [('tower',[x for x in window if x['name'] in tower]),('total',window)]:
        sizes[key].append(dict(start=group[0]['start'],end=group[-1]['end'],peak=max(x['peak'] for x in group),
                               reserved=max(x['reserved'] for x in group)))
mib=2**20
peak=max(s['peak'] for s in plain)
base=min(s['base'] for s in plain)
print(f"""# Pilot 16 | {out.name}

Original mouse ACESO step 14,500 on one L40S, one 524,288 bp window and 64 fixed cell embeddings per forward pass. BF16 autocast, evaluation mode, forward strand, no gradients or DNA feature reuse. Includes DNA through final predictions, excludes data loading and host transfers. Original checkpoint weights were verified by fingerprint. Ten warmups, then six alternating rounds of 64 uninstrumented and 64 segmented passes each. Instrumented predictions matched the uninstrumented output exactly on the smoke check.

Uninstrumented CUDA event mean {t:.4f} ms, median {median(x['total'] for x in plain):.4f} ms, SD {stdev(x['total'] for x in plain):.4f} ms. Segmented mean {ts:.4f} ms ({100*(ts/t-1):+.3f}%). Component percentages use the segmented total. The tower subtotal contains the seven rows directly below it. No parent times are added to their children.

PyTorch memory was measured separately over 64 windows. Each peak includes all live tensors. Local growth is the largest peak minus entry within a single invocation, including workspaces. For the tower subtotal this is relative to tower entry. Reserved memory is the allocator pool. Memory columns are non-additive.""")
table('Measured CUDA events and allocator peaks','Stage','Mean ms','%','Peak allocated MiB','Peak reserved MiB','Local growth MiB','Above baseline MiB')
for k,label in labels.items():
    v=mean(x[k] for x in seg)
    group=sizes[k]
    p=max(x['peak'] for x in group)
    row(label,f'{v:.4f}',f'{100*v/ts:.4f}',*[f'{x/mib:.2f}' for x in (p,max(x['reserved'] for x in group),
        max(x['peak']-x['start'] for x in group),p-base)])
print(f"\nUninstrumented baseline {base/mib:.2f} MiB, peak allocated {peak/mib:.2f} MiB, reserved {max(x['reserved'] for x in plain)/mib:.2f} MiB.")
print("""
Dense attention spans the two matrix multiplies, scaling, bias application, soft cap, softmax, casts and head merge. Separate pair updates include row attention. Bias construction includes expansion. Other tower includes Q/K/V normalization, RoPE, residuals, organism conditioning and boundary work. FFN includes its internal normalization. Output projection is the MHA linear layer. Embedding times include post-decoder pooling where indicated.""")
f=mean(x['dense'] for x in seg)/ts
table('Idealized acceleration of dense attention only','Attention factor','Estimated ms','Speedup','Latency saved %')
for rate in (2,4,10,float('inf')):
    frac=1-f+f/rate
    row(rate,f'{t*frac:.3f}',f'{1/frac:.5f}x',f'{100*(1-frac):.3f}')
print(f"\nAmdahl estimate uses the plain baseline and attention share {f:.7f}. All other operations and tensor contracts are held fixed, with zero added sparse routing cost. No sparse model was run.")
if (out/'live.json').exists():
    live=load('live.json')
    print(f"\nAllocator replay reached {live['reconstructed']/mib:.2f} MiB against {live['peak']/mib:.2f} MiB directly measured. Peak-triggering allocation {live['trigger'][0]/mib:.2f} MiB. Stack {' / '.join(live['trigger'][1][:5])}.")
if (out/'profiler.json').exists():
    p=load('profiler.json')
    table('PyTorch profiler cross-check, three additional passes','Component','Mean self CUDA ms')
    for k,v in p['ms'].items():
        row(labels[k],f'{v:.4f}')
    print('\nSummed self-device times are a separate kernel accounting check. They exclude gaps. Dense operators by self CUDA time include '+', '.join(f'{k} ({v:.4f} ms)' for k,v in p['ops']['dense'][:10])+'.')
print("""
## Peak memory bound

The live peak is in the 768-channel, width-5 convolution in the encoder DNA embedder, before the first transformer block. The allocation that triggers it is consistent with a convolution workspace. The trace also shows the padded input, GELU result and other convolution tensors alive together. The replay uses recorded request sizes, while the peak counters include allocator rounding. The counters are authoritative.
""")
table('Largest concurrent requests at peak','MiB','Source')
for size,frames in live['largest'][:6]:
    row(f'{size/mib:.3f}',' / '.join(frames[:2]))
encoder=max(x['peak'] for x in sizes['encoder'])
print(f"""
A change restricted to dense attention cannot remove any allocations at the earlier encoder peak. The most optimistic reduction in pipeline peak allocated memory is {(peak-encoder)/mib:.2f} MiB. Dense attention's largest local increase is {max(x['peak']-x['start'] for x in sizes['dense'])/mib:.2f} MiB. Even that includes required output and intermediate storage. Reserved memory reflects allocator reuse, so no reduction in reserved memory is assumed.

The profiler's CPU-parent aggregation omitted the 1 bp embedding and pooling interval. The complete partition is from CUDA events. GPU annotations in the raw trace overlap device kernels and are excluded from the self-time accounting. The dense path had 54 batched matrix multiplies and 27 softmax calls over three profiles. Replacing all dense operations would require skipping off-route bias application, soft-capping, normalization, casts and copies as well as score and value products. Bias generation is separate and held fixed. Sparse selection, gathering and attention still cost time.
""")
