"""Finish the developmental panel from the existing Pilot 11-A checkpoint."""
from train import r, ev, LOG, SSA, developmental, torch

torch.manual_seed(0)
model = r.frozen()
assert r.fingerprint(model)==LOG['frozen_verified',None]['fingerprint']
net = SSA(film=True)
net.query_scale = LOG['FiLM',None]['scale']
net.load_state_dict(ev.load(r.OUT.parent/'run-57066175/ssa-1000.pt'))
net.requires_grad_(False).eval().cuda()
r.record('source',training_job=57066175,step=1000,alpha=net.alpha.item())
developmental(model,net)
