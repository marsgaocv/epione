"""Render the Pilot 9 report using the two saved job logs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def events(job):
    return [json.loads(x) for x in Path(f'metrics-{job}.jsonl').read_text().splitlines()]


p8, p9 = events(56661118), events(56675546)
assert p9[-1]['event']=='done'
base = next(x['metrics'] for x in p9 if x['event']=='baseline')
steps = [0,100,250,500,1000]
names = {'SSA':'P8 SSA','MLP':'P9-A MLP','Dense':'P9-B Dense'}
scores = {k:{e['step']:e for e in log if e['event'] in ('ssa','eval') and e.get('model','SSA')==k}
          for k,log in zip(names,[p8,p9,p9])}
params = {e['model']:e['params'] for e in p9 if e['event']=='init'}
params['SSA']=scores['SSA'][1000]['trainable']
bench = {e['model']:e for e in p9 if e['event']=='benchmark'}
keys=['val_pearson_log','val_pearson_per_cell','val_spec_r','train_loss','val_loss']
print("""# Pilot 9 DNA-only controls

Job 56675546 trained two controls and benchmarked them alongside frozen ACESO and the unchanged Pilot 8 checkpoint from job 56661118. All use the same fixed mouse validation windows and cells. Both runs matched the original 8,000 training draws, readout fingerprint and step-zero predictions.

P9-A applies a 1536 to 128 to 1536 GELU MLP to each 64-token mean independently. A zero-initialized output bias matches the active parameter count exactly. P9-B uses the exact initial query, key, value and output weights of P8. Its 96 normalized queries use scale 4.002770972681434 and attend to all 6,144 tokens through four 16-dimensional SDPA heads. Both use a zero-initialized scalar gate and the frozen ACESO readout.

![Training and validation](pilot9-curves.png)

## Fixed-panel metrics

|Model|Step|Log Pearson|Per-cell Pearson|Specificity r|Training loss|Validation loss|Gate|
|---|---|---|---|---|---|---|---|""")


def row(*cells):
    print('| '+' | '.join(map(str,cells))+' |')


row('Frozen','NA',*[f'{base[k]:.11g}' for k in keys],'NA')
for n in steps:
    for name,label in names.items():
        e=scores[name][n]
        assert scores[name][0]['metrics']==base
        row(label,n,*[f"{e['metrics'][k]:.11g}" for k in keys],f"{e['alpha']:.7g}")

print("""
## Matched benchmark

Single L40S, cached GPU DNA features and cell states, including the original cell-conditioned readout. One window with 64 cells per inference, 32 warmup calls and 256 timed calls. Training uses eight sequential windows with 64 cells each, loss, gradient accumulation and clipping, five warmup batches and 40 timed batches. Timers use CUDA synchronization before and after each series. Peak memory is allocated GPU memory with the eight resident panel examples. Benchmarks exclude feature extraction, data transfer and optimizer updates. All three sets of checkpoint weights were verified unchanged. P8 repeats attention across the cell axis. Both controls share one DNA update across cells. These implementation timings cannot isolate the cost of sparsity.

|Model|Active parameters|Training windows/s|Training peak MiB|Inference ms/window|Inference peak MiB|
|---|---|---|---|---|---|""")
for name,label in {'Frozen':'Frozen',**names}.items():
    e=bench[name]
    row(label,params.get(name,0),*[f"{e['windows_s']:.3f}",f"{e['training_gib']*1024:.2f}"] if name!='Frozen' else ['NA','NA'],
        f"{e['inference_ms']:.4f}",f"{e['inference_gib']*1024:.2f}")

print("""
## Actual training

These are the full 1,000 optimizer steps with sampling, transfers and AdamW. The final column includes five evaluations and checkpoint writing after caching. P8 comes from its original job on the same GPU model. P9-A and P9-B shared the feature extraction.

|Model|Step ms|Windows/s|Training seconds|With evaluations (s)|
|---|---|---|---|---|""")
trained = {e['model']:e for e in p9 if e['event']=='trained'}
p8_eval=next(e['seconds'] for e in p8 if e['event']=='done')-next(e['seconds'] for e in p8 if e['event']=='adamw')
for k,label in names.items():
    t=next(e['mean_step_s'] for e in p8 if e['event']=='train' and e['step']==1000)*1000 if k=='SSA' else trained[k]['training_s']
    row(label,f'{t:.3f}',f'{8000/t:.3f}',f'{t:.3f}',f"{p8_eval if k=='SSA' else trained[k]['with_eval_s']:.3f}")
print(f"\nPilot 9 elapsed through benchmarks {p9[-1]['seconds']:.1f} s. Shared extraction peak {next(e['peak_gib'] for e in p9 if e['event']=='extraction'):.3f} GiB.")
fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
for ax,key,title in zip(axs.flat,keys+['batch'],['Log Pearson','Per-cell Pearson','Specificity r','Training loss','Validation loss','Sampled batch loss']):
    for (name,label),color,marker in zip(names.items(),['#335d9a','#ac471f','#007c70'],['o','s','^']):
        if key=='batch':
            points=[e for e in (p8 if name=='SSA' else p9) if e['event']=='train' and e.get('model','SSA')==name]
            assert len(points)==40
            ax.plot([e['step'] for e in points],[e['loss'] for e in points],color=color,lw=1.2,label=label)
        else:
            ax.plot(steps,[scores[name][n]['metrics'][key]-base[key] for n in steps],marker=marker,
                    ms=4,color=color,label=label)
    if key!='batch':
        ax.axhline(0,color='.32',ls='--',lw=1,label='Frozen')
    ax.set_title(title+('' if key=='batch' else ' change vs frozen'))
    ax.grid(alpha=.2)
    ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useOffset=False)
    ax.set_xlabel('Optimizer step')
axs.flat[0].legend(fontsize=8)
fig.savefig('pilot9-curves.png',dpi=160)
