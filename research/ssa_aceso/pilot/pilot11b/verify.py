"""Run the corrected P11-A evaluator without changing its computation."""
from pilot11a.train import r, ev, LOG, SSA, developmental, torch, np, pd
torch.manual_seed(0)
model=r.frozen()
assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
net=SSA(film=True)
net.query_scale=LOG['FiLM',None]['scale']
net.load_state_dict(ev.load(r.OUT.parent/'run-56637761/ssa-1000.pt'))
net.requires_grad_(False).eval().cuda()
developmental(model,net)
fc=pd.read_csv(r.OUT/'fc.tsv',sep='\t').rename(columns={'P11A':'P7'})
ref=pd.read_csv(ev.HERE/'fc.tsv',sep='\t')[fc.columns]
y=pd.read_csv(ev.HERE/'peaks.tsv',sep='\t').logFC
def score(x):
    return np.array([np.corrcoef(x,y)[0,1],np.mean(np.sign(x)==np.sign(y)),np.polyfit(y,x,1)[0]])
a,b=score(fc.P7),score(ref.P7)
assert np.load(r.OUT/'totals.npz')['windows']==610 and len(y)==1228
r.record('replay',actual=a.tolist(),reference=b.tolist(),max_abs_fc=float(np.abs(fc.values-ref.values).max()))
np.testing.assert_allclose(a,b,atol=1e-7,rtol=0)
r.record('passed',windows=610)
