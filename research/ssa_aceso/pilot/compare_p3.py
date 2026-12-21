"""Print matched Pilot 2 and 3 results from the saved evaluation records."""
import json
from pathlib import Path
import sys

p2 = Path('run-56574081')
p3 = Path(sys.argv[1])
for name in ('windows.tsv','cell_indices.npy','training_cells.npy'):
    assert (p2/name).read_bytes() == (p3/name).read_bytes()
rows = [list(map(json.loads,(p/'metrics.jsonl').read_text().splitlines())) for p in (p2,p3)]
def event(i, name):
    return next(r for r in rows[i] if r['event']==name)

assert event(0,'frozen_verified')['fingerprint']==event(1,'frozen_verified')['fingerprint']
assert event(0,'baseline')['metrics']==event(1,'baseline')['metrics']
assert event(1,'diagnostics_done')['identical_initialization']
cal = event(1,'calibration')
print('# Pilot 2 and Pilot 3\n')
print('Training RMS %.8f, normalized sum RMS %.8f, fixed scale %.8f.\n' % (
    cal['original_rms'],cal['unit_sum_rms'],cal['scale']))
print('Pilot 2 first and Pilot 3 second in each column.\n')
def table(data,keys):
    print('| Step | '+' | '.join(keys)+' |')
    print('|---:|'+'---:|'*len(keys))
    for step in data[0]:
        print('| '+str(step)+' | '+' | '.join(' / '.join(f'{d[step][k]:.8g}' for d in data) for k in keys)+' |')
    print()
checkpoints=[{r['step']:{**r['metrics'],'gate':r['alpha'],'Jaccard':r['jaccard']}
              for r in run if r['event']=='ssa'} for run in rows]
table(checkpoints,['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss','train_loss','gate','Jaccard'])
diags=[json.loads(p.read_text()) for p in [Path('diagnostic-56579935.json'),p3/'diagnosis.json']]
stats=[{step:v['stats'] for step,v in d.items()} for d in diags]
for k,v in stats[0].items():
    v.update(pre_dna=v['qdna'],pre_cell=v['qcell'])
table(stats,['pre_dna','pre_cell','qdna','qcell','cos_combined','cos_cell'])
table(stats,['sd_dna','sd_cell','sd_total','sd_across_cells','sd_centered','margin','pair_sd','reversal'])
table(stats,['original','dna_match','cell_match','dna','cell'])
print('Permutation changes (shuffled minus original)\n')
table([{s:v['delta'] for s,v in d.items()} for d in diags],['val_pearson_log','val_pearson_per_cell','val_spec_r','val_loss'])
for i in range(2):
    end = [r for r in rows[i] if r['event']=='ssa'][-1]
    print('Pilot %d averaged %.6f seconds per step and reached step 1000 with evaluation at %.2f seconds.\n' %
          (i+2,end['mean_step_s'],end['seconds']))
