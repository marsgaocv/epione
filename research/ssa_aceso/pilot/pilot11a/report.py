"""Compare Pilot 11-A with the archived Pilot 7 and Pilot 10 evaluations."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
evaluation=Path(sys.argv[2]) if len(sys.argv)>2 else out
p10 = Path(__file__).resolve().parents[1]/'pilot10'


def records(path):
    return {(e['event'],e.get('step')):e for e in map(json.loads,path.read_text().splitlines())}


log = records(out/'metrics.jsonl')
elog=records(evaluation/'metrics.jsonl')
if evaluation!=out:
    assert elog['source',1000]['alpha']==log['eval',1000]['alpha']
old = records(p10.parent/'metrics-56637761.jsonl')
loss = pd.DataFrame([log['train',i] for i in range(1,1001)])
assert np.isfinite(loss[['atac','stage','total']]).all().all()
assert np.allclose(loss.atac+loss.stage,loss.total)
assert log['frozen',None]['metrics']==old['baseline',None]['metrics']
assert log['eval',0]['metrics']==old['ssa',0]['metrics']
assert log['trained',None]['paired']==loss.paired.sum()
assert log['trained',None]['triple_count']==127
s = np.load(out/'sampling.npz')
p = np.load(p10.parent/'run-56637761/training_cells.npy')
assert np.array_equal(p[s['triples']==-1],s['cells'][s['triples']==-1])


def row(*items):
    print('| '+' | '.join(map(str,items))+' |')


def table(title,*cols):
    print('\n## '+title+'\n')
    row(*cols)
    row(*['---']*len(cols))


def score(x):
    return [np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]]


print(f"""# Pilot 11-A stage contrast

Training job {out.name}. The developmental evaluator stopped at setup due to an extra readout index. The corrected evaluation resumed from step 1,000 in {evaluation.name} without retraining. The 14,500-step mouse ACESO decoder and its readout were frozen. Pilot 7 weights at step zero, fixed scale, 256 training windows, 64 validation windows, seed 0, 64 cells per window, eight windows per update and 1,000 updates were preserved. AdamW used 1e-4 learning rate, 0.01 decay, 1e-12 epsilon except 1e-8 for the gate, and norm clipping at 1.

The archived GSE205117 stage-only and axis trainers have identical within_kl functions. Section 1.6 of REPRODUCE_model_training.md and the archived run logs confirm 127 eligible stage triples. The manuscript text was unavailable for independent verification. The published Axis-Contrast comparator also used RNA axes. Pilot 11-A used only developmental stage.

A deterministic (0, epoch, window index, 7919) stream assigned a 50% contrast probability on each window visit. It kept Pilot 7's epoch-dependent draws on ordinary visits. On {loss.paired.sum()} of 8,000 visits it instead drew one of 127 eligible type and ordered stage pairs uniformly and sampled 32 distinct nuclei per stage without replacement. Both groups received the same ATAC objective. No extra examples were added.

The original trainer sums each half across cells and 32 adjacent bins (1,024 bp), rescales each predicted half to its observed window total, then computes insertion-weighted KL of the observed early/late split against predicted shares. On paired windows the multiplier is detached ATAC divided by detached KL floored at 1e-6. The original in-place ATAC epsilon is applied to local copies before KL. Reported ATAC and stage contributions average over all eight windows, with zero stage contribution on ordinary visits. Raw KL averages only over paired visits.
""")
table('Fixed panels','Model','Step','Log Pearson','Per-cell Pearson','Specificity r','Validation ATAC','Train panel ATAC','Gate','Cross-cell Jaccard')
def panel(name,step,e):
    m=e['metrics']
    row(name,step,*[f'{m[k]:.11g}' if k in m else '—' for k in ['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss']],
        *[f'{e[k]:.7f}' if k in e else '—' for k in ['alpha','jaccard']])
panel('Frozen',14500,log['frozen',None])
panel('Axis-Contrast',4000,log['axis',None])
for i in [0,100,250,500,1000]:
    panel('P7',i,old['ssa',i])
    panel('P11-A',i,log['eval',i])
table('Training objective by interval','Steps','Paired visits','ATAC','Raw KL','Scaled stage','Total')
for a,b in [(0,100),(100,250),(250,500),(500,1000),(0,1000)]:
    d=loss.iloc[a:b]
    row(f'{a+1}–{b}',d.paired.sum(),*[f'{x:.10g}' for x in [d.atac.mean(),(d.raw_kl*d.paired).sum()/d.paired.sum(),d.stage.mean(),d.total.mean()]])
y=pd.read_csv(p10/'peaks.tsv',sep='\t').logFC.to_numpy()
prior=pd.read_csv(p10/'fc.tsv',sep='\t')
fc=pd.read_csv(evaluation/'fc.tsv',sep='\t')
assert len(y)==len(fc)==len(prior)==1228 and np.isfinite(fc.to_numpy()).all()
table('Developmental fold-4 evaluation','Model','Pearson r','Direction accuracy','OLS slope')
for k in ['StageA','P7','P11A','Contrast']:
    row(k,*[f'{v:.8f}' for v in score(fc[k] if k=='P11A' else prior[k])])
print('\nPilot 10 job 56756065 supplies the other three rows. All use the same 610 fold-4 windows, both strands, 3,086 cells and 1,228 peak-type pairs. Normalization is restricted to the fold-4 panel. Both SSA adapters use step 1,000. The 4,000-step axis decoder was selected on this validation metric.')
table('Paired index swaps, mean ± sample SD','Model','Routing','Pearson r','Direction accuracy','Slope','RMS log2FC change','Prediction RMS change (%)')
for name,x,path in [('P7',prior,p10),('P11A',fc,evaluation)]:
    f=np.load(path/'totals.npz')
    assert f['windows']==610
    sq=f['sq']
    row(name,'Original',*[f'{v:.8f}' for v in score(x[name])],0,0)
    results=[]
    for i,k in enumerate(['same','cross']):
        samples=[]
        for j in range(20):
            z=x[f'{k}{j}']
            samples.append(score(z)+[np.sqrt(((z-x[name])**2).mean()),100*np.sqrt(sq[1+20*i+j]/sq[0])])
        results.append(np.array(samples))
    for k,a in zip(['Same','Cross','Cross minus same'],[*results,results[1]-results[0]]):
        row(name,k,*[f'{v:.7f} ± {sd:.7f}' for v,sd in zip(a.mean(0),a.std(0,ddof=1))])
    print(f"\n{name} cross-stage r lower in {sum(results[1][:,0]<results[0][:,0])}/20 pairs.\n")
    if name=='P7':
        table('Pilot 11-A paired results','Model','Routing','Pearson r','Direction accuracy','Slope','RMS log2FC change','Prediction RMS change (%)')
print('\nOnly Top-4 indices were exchanged, using the same 20 deterministic pairings as Pilot 10. Each pairing exchanged 3,020 cells and left 66 unmatched slots unchanged. The spreads describe permutation variability only.')
table('Runtime','Model','Training seconds','ms per step','Peak allocated GiB through training')
row('P7',round(old['ssa',1000]['mean_step_s']*1000,3),round(old['ssa',1000]['mean_step_s']*1000,3),round(old['done',None]['peak_gib'],3))
t=log['trained',None]
row('P11-A',round(t['train_seconds'],3),round(t['train_seconds'],3),round(t['peak'],3))
d=elog['done',None]
print(f"\nPilot 11-A developmental evaluation took {d['developmental_s']:.1f} s. The job completing the developmental panel ({evaluation.name}) took {d['seconds']:.1f} s and reached {d['peak']:.3f} GiB peak allocation.")
