"""Single GPU, one frozen checkpoint, one adapter. Run through frozen_pilot.sbatch."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr
from scooby.utils.utils import poisson_multinomial_torch
from epione.models import aceso
from epione.models.aceso._alphagenome import batch_conv
from adapter import SSA, jaccard, readout
from data import dataset, SHA, sample_cells, binned_targets

START = int(os.environ['PILOT_START'])
OUT = Path(sys.argv[1])
OUT.mkdir()
STEPS = (0, 100, 250, 500, 1000)
CK = Path(os.environ['ACESO_WEIGHTS']) / 'aceso_sparse/decoder_ag_scooby_ft160k_mixed.best.pt'


def now():
    torch.cuda.synchronize()
    return time.time() - START


def peak():
    return torch.cuda.max_memory_allocated() / 2**30


def record(event, **values):
    line = json.dumps(dict(event=event, seconds=now(), **values), allow_nan=False)
    print(line, flush=True)
    with (OUT / 'metrics.jsonl').open('a') as log:
        print(line, file=log)


def frozen():
    file = hf_hub_download(os.environ['AG_REPO'], 'model_all_folds.safetensors',
                           revision=os.environ['AG_REVISION'])
    model = aceso.build_decoder(512, device='cuda', backbone='alphagenome', checkpoint=file)
    ck = torch.load(CK, map_location='cpu', weights_only=False)
    assert ck['step'] == 14500 and len(ck['model']) == 156
    assert set(ck['model']) == {n for n, p in model.named_parameters() if p.requires_grad}
    assert not model.load_state_dict(ck['model'], strict=False).unexpected_keys
    return model.requires_grad_(False).eval()


def fingerprint(model):
    assert not any(m.training for m in model.modules())
    sha = hashlib.sha256()
    for p in model.parameters():
        assert not p.requires_grad and p.grad is None
        sha.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return sha.hexdigest()


def loss(p, y):
    # Upstream implementation adds epsilon in place to both arguments.
    return poisson_multinomial_torch(p.float().clone(), y.clone(), total_weight=0.2)


@torch.no_grad()
def extract(model, ds, ids, i):
    x, rc, y, z = ds[i]
    assert not rc and np.array_equal(z.numpy(), ds.embedding[ids[i]])
    x, z, y = x.T[None].cuda(), z[None].cuda(), y[None].cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = model.forward_seq_to_emb(x)
        w, b = model.forward_cell_embs_only(z)
        base = model.forward_convs_on_emb(h, w, b).float()
        logits = batch_conv(h, w.to(h.dtype), b.to(h.dtype))
        if i == 0:
            torch.testing.assert_close(base, model(x, z).float())
    assert h.shape == (1, 1536, 6144) and base.shape == y.shape == (1, 6144, 64)
    return tuple(t.cpu() for t in (h, z, w, logits, y, base))


class EpochCells:
    """Reuse Pilot 1 DNA and evaluation examples. Refresh training inputs together."""
    def __init__(self, ds, ids, cache, model):
        first = OUT.parent / 'run-56568719'
        assert (OUT / 'windows.tsv').read_bytes() == (first / 'windows.tsv').read_bytes()
        self.fixed = np.load(first / 'cell_indices.npy')
        np.testing.assert_array_equal(ids, self.fixed)
        self.ds, self.cache, self.model = ds, cache, model
        self.targets = []
        self.epoch = 0
        self.used = np.full((32,256,64), -1, dtype=np.int32)

    def append(self, i):
        self.ds.reader.capture = i < 256
        item = extract(self.model, self.ds, self.fixed, i)
        self.cache.append(item)
        if i < 256:
            targets = binned_targets(self.ds)
            np.testing.assert_array_equal(targets[self.fixed[i]].toarray().T, item[4][0].numpy())
            self.targets.append(targets)

    @torch.no_grad()
    def __getitem__(self, i):
        cells = sample_cells(self.epoch, i, len(self.ds.embedding))
        if self.epoch:
            assert not np.array_equal(cells, self.used[self.epoch-1,i])
        self.used[self.epoch,i] = cells
        h = self.cache[i][0].cuda()
        z = torch.from_numpy(self.ds.embedding[cells])[None].cuda()
        y = torch.from_numpy(self.targets[i][cells].toarray().T.copy())[None].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            w, b = self.model.forward_cell_embs_only(z)
            logits = batch_conv(h, w.to(h.dtype), b.to(h.dtype))
            base = self.model.forward_convs_on_emb(h, w, b).float()
        return h, z, w, logits, y, base

    def verify_validation(self):
        for i in range(256,320):
            np.testing.assert_array_equal(self.cache[i][1][0].numpy(), self.ds.embedding[self.fixed[i]])


def initialize(film=False, pilot6=False):
    torch.manual_seed(0)
    net = SSA(film=film).cuda()
    if pilot6:
        from optimizer_p6 import adamw
        return net, adamw(net, pilot7=os.getenv('PILOT7') == '1')
    return net, torch.optim.AdamW(net.parameters(), lr=1e-4)


def step(net, opt, cache, indices, check=False, first_initial=None):
    net.train()
    opt.zero_grad(set_to_none=True)
    total = 0
    for i in indices:
        h, z, w, logits, y, base = (t.cuda() for t in cache[i])
        u, _ = net(h, z)
        p = readout(logits, w, u)
        value = loss(p, y)
        if check:
            torch.testing.assert_close(p, base, rtol=0.005, atol=1e-7)
            torch.testing.assert_close(value, loss(base, y), rtol=0.001, atol=1e-7)
        (value / 8).backward()
        total += value.detach() / 8
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    if first_initial is not None:
        from optimizer_p6 import measure
        measure(OUT/'optimizer.csv', net, opt, 0, first_initial)
    opt.step()
    return total.item()


@torch.no_grad()
def evaluate(cache, net=None, baseline=None):
    if net is not None:
        net.eval()
    losses, spec, overlap, pred, truth = [], [], [], [], []
    for i, item in enumerate(cache):
        h, z, w, logits, y, base = (t.cuda() for t in item)
        p = base
        if net is not None:
            update, top = net(h, z)
            p = readout(logits, w, update)
            if baseline is not None:
                torch.testing.assert_close(p, base, rtol=0.005, atol=1e-7)
            if i >= 256 and top is not None:
                overlap.append(jaccard(top))
        losses.append(loss(p, y))
        if i < 256:
            continue
        pred.append(p[0].cpu().numpy())
        truth.append(y[0].cpu().numpy())
        a, b = [t[0].reshape(-1, 32, 64).sum(1).log1p() for t in (p, y)]
        a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
        keep = b.abs().sum(1) > 0
        r = (a*b).sum(1) / (a.norm(dim=1)*b.norm(dim=1) + 1e-8)
        spec.append(r[keep].mean() if keep.any() else p.new_zeros(()))
    a, b = [np.log1p(np.concatenate(x)) for x in (pred, truth)]
    metrics = dict(train_loss=torch.stack(losses[:256]).mean().item(),
                   val_loss=torch.stack(losses[256:]).mean().item(),
                   val_pearson_log=float(pearsonr(a.ravel(), b.ravel())[0]),
                   val_pearson_per_cell=float(np.nanmean([pearsonr(x,y)[0] for x,y in zip(a.T,b.T)])),
                   val_spec_r=torch.stack(spec).mean().item())
    return metrics, torch.stack(overlap).mean().item() if overlap else None


@torch.no_grad()
def calibrate(net, train):
    # RMS L2 across all epoch-zero training windows, blocks and cell draws.
    net.query_scale = 1.
    sums = torch.zeros(2, device='cuda', dtype=torch.float64)
    for i in range(256):
        x = train.cache[i][0].cuda()[0].T.float().reshape(96,64,1536)
        ids = sample_cells(0, i, len(train.ds.embedding))
        z = torch.from_numpy(train.ds.embedding[ids]).cuda()
        d, c = net.local(x.mean(1))[None], net.cell(z)[:,None]
        for j,q in enumerate((d+c,net.combine(d,c))):
            sums[j] += q.double().square().sum(-1).mean()
    original, unit_sum = (sums/256).sqrt().tolist()
    scale = original/unit_sum
    assert 0 < scale < float('inf')
    record('calibration', original_rms=original, unit_sum_rms=unit_sum, scale=scale,
           windows=256, epoch=0, eps=1e-6)
    return scale


def main():
    torch.manual_seed(0)
    record('config', checkpoint=str(CK), bed_sha256=SHA, seed=0, steps=STEPS,
           windows=[256,64], cells=64, accum=8, lr=1e-4, chunk=64, block=64,
           heads=4, hidden=64, top_k=4, rc=False, shift=0, gpu=torch.cuda.get_device_name())
    ds, ids = dataset(OUT)
    model = frozen()
    original = fingerprint(model)
    cache = []
    pilot3 = os.getenv('PILOT3') == '1'
    pilot4 = os.getenv('PILOT4') == '1'
    pilot8 = os.getenv('PILOT8') == '1'
    pilot7 = os.getenv('PILOT7') == '1'
    assert not pilot8 or pilot7
    pilot6 = pilot7 or os.getenv('PILOT6') == '1'
    pilot5 = pilot6 or os.getenv('PILOT5') == '1'
    assert sum((pilot3, pilot4, pilot5)) <= 1
    resample = pilot5 or pilot4 or pilot3 or os.getenv('PILOT2') == '1'
    train = EpochCells(ds, ids, cache, model) if resample else cache

    def add_window(i):
        if resample:
            train.append(i)
        else:
            cache.append(extract(model, ds, ids, i))

    t = now()
    for i in range(8):
        add_window(i)
    extract_sec = (now()-t)/8
    shared_peak = peak()
    torch.cuda.reset_peak_memory_stats()
    net, opt = initialize(film=pilot5, pilot6=pilot6)
    scale = None
    if pilot3 or pilot4 or pilot5:
        for i in range(8,256):
            add_window(i)
            if len(cache)%40 == 0:
                record('cached', windows=len(cache))
        if pilot4 or pilot5:
            prior = OUT.parent / 'run-56583157'
            rows = map(json.loads, (prior/'metrics.jsonl').read_text().splitlines())
            scale = next(r['scale'] for r in rows if r['event']=='calibration')
            net.dna_only = pilot4 or pilot8
            record('FiLM' if pilot5 and not pilot8 else 'B-SSA', scale=scale, source=prior.name, eps=1e-6)
        else:
            scale = calibrate(net, train)
        net.query_scale = scale
    inactive = {'cell.weight','gamma.weight','gamma.bias'} if pilot8 else set()
    count = sum(p.numel() for k,p in net.named_parameters() if k not in inactive)
    assert all(p.requires_grad for p in net.parameters())
    t = now()
    for n in range(2):
        value = step(net, opt, train, range(8), check=n == 0)
        if pilot4:
            assert net.cell.weight.grad is None
        norms = {k:p.grad.norm().item() for k,p in net.named_parameters()
                 if k not in inactive and not (pilot4 and k == 'cell.weight')}
        assert all(p.grad is None for k,p in net.named_parameters() if k in inactive)
        assert norms['alpha'] > 0 and net.alpha.item() != 0
        if n:
            assert min(norms.values()) > 0
        record('smoke', step=n+1, loss=value, gradients=norms, alpha=net.alpha.item())
    seconds = (now()-t)/2
    assert fingerprint(model) == original
    # Allow a full training microbatch per evaluation window plus CPU metrics.
    estimate = now() + 1.25*((320-len(cache))*extract_sec + (1000+6*320/8)*seconds + 300)
    record('cost', step_s=seconds, extract_s=extract_sec, projected_gpu_hours=estimate/3600,
           smoke_peak_gib=peak(), extraction_peak_gib=shared_peak, trainable=count)
    if estimate > 8*3600:
        raise SystemExit('Projected budget exceeded')
    del net, opt
    for i in range(len(cache),320):
        add_window(i)
        if len(cache)%40 == 0:
            record('cached', windows=len(cache))
    assert fingerprint(model) == original
    shared_peak = max(shared_peak, peak())
    record('frozen_verified', fingerprint=original, shared_peak_gib=shared_peak)
    if resample:
        # Retain only the original frozen readout for new cell draws.
        del model.ag
        readout_hash = fingerprint(model)
        train.used.fill(-1)  # discard smoke draws
        record('sampling', seed=0, key=['seed','epoch','window_index'], replace=True,
               fixed_evaluation='run-56568719', readout_hash=readout_hash)
    del model, ds
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = now()
    base, _ = evaluate(cache)
    record('baseline', metrics=base, trainable=0, eval_s=now()-t, peak_gib=peak())
    torch.cuda.reset_peak_memory_stats()
    net, opt = initialize(film=pilot5, pilot6=pilot6)
    net.query_scale = scale
    net.dna_only = pilot4 or pilot8
    if pilot3 or pilot4 or pilot5:
        prior = OUT.parent / ('run-56583157' if pilot4 or pilot5 else 'run-56574081')
        initial = torch.load(prior/'ssa-0.pt', map_location='cpu', weights_only=True)
        state = net.state_dict()
        assert all(torch.equal(state[k].cpu(),p) for k,p in initial.items())
        if pilot5:
            assert not net.gamma.weight.count_nonzero() and not net.gamma.bias.count_nonzero()
        for name in ('windows.tsv','cell_indices.npy'):
            assert (OUT/name).read_bytes() == (prior/name).read_bytes()
    if pilot6:
        from optimizer_p6 import measure
        prior = OUT.parent / ('run-56634250' if pilot7 else 'run-56589307')
        if pilot8:
            prior = OUT.parent / 'run-56637761'
        initial = torch.load(prior/'ssa-0.pt',map_location='cpu',weights_only=True)
        assert initial.keys() == state.keys() and all(torch.equal(state[k].cpu(),v) for k,v in initial.items())
        for name in ('windows.tsv','cell_indices.npy'):
            assert (OUT/name).read_bytes() == (prior/name).read_bytes()
        record('adamw', gamma_eps=opt.param_groups[1]['eps'], other_eps=opt.param_groups[int(pilot7)]['eps'],
               gate_eps=opt.param_groups[0]['eps'],
               weight_decay=opt.param_groups[0]['weight_decay'], betas=opt.param_groups[0]['betas'])
    elapsed = 0.
    for n in range(1001):
        if now() > 28500:
            raise SystemExit('Budget guard')
        if n:
            offset = ((n-1)*8)%256
            if not offset:
                order = np.random.default_rng((0,(n-1)//32)).permutation(256)
            t = now()
            if resample:
                train.epoch = (n-1)//32
            if pilot6 and n in STEPS:
                before = {k:p.detach().clone() for k,p in net.named_parameters()}
            value = step(net, opt, train, order[offset:offset+8],
                         first_initial=initial if pilot6 and n==1 else None)
            elapsed += now()-t
            if pilot6 and n in STEPS:
                measure(OUT/'optimizer.csv', net, opt, n, initial, before)
            if n%25 == 0:
                record('train', step=n, loss=value, mean_step_s=elapsed/n)
        if n in STEPS:
            t = now()
            if resample:
                train.verify_validation()
            metrics, overlap = evaluate(cache, net, base if n == 0 else None)
            if pilot5:
                with torch.no_grad():
                    gamma = net.gamma(torch.cat([item[1] for item in cache[256:]]).cuda())
                    record('gamma', step=n, mean_abs=gamma.abs().mean().item(),
                           rms=gamma.square().mean().sqrt().item(),
                           cell_sd=gamma.std(1,unbiased=False).mean().item())
                if n == 0:
                    ref = next(r for r in map(json.loads,(prior/'metrics.jsonl').read_text().splitlines())
                               if r['event']=='ssa' and r['step']==0)
                    assert metrics == ref['metrics'] and overlap == (1. if pilot8 else ref['jaccard'])
            delta = {k:(v-base[k])*(-1 if k.endswith('loss') else 1) for k,v in metrics.items()}
            pct = {k:100*v/abs(base[k]) if base[k] else None for k,v in delta.items()}
            record('ssa', step=n, metrics=metrics, gain=delta, gain_pct=pct, alpha=net.alpha.item(),
                   jaccard=overlap, trainable=count, peak_gib=peak(), eval_s=now()-t,
                   mean_step_s=elapsed/n if n else None)
            torch.save(net.state_dict(), OUT / f'ssa-{n}.pt')
    if resample:
        assert fingerprint(train.model) == readout_hash
        assert (train.used[:,:,0] >= 0).sum() == 8000
        np.save(OUT / 'training_cells.npy', train.used)
        record('verified', validation_fixed=True, readout_unchanged=True, draws=8000)
    if pilot4:
        np.testing.assert_array_equal(train.used, np.load(prior/'training_cells.npy'))
        assert torch.equal(net.cell.weight.detach().cpu(), initial['cell.weight'])
        record('B-SSA_verified', identical_draws=True, identical_initialization=True,
               cell_projection_unchanged=True)
    record('done', gpu_hours=now()/3600, peak_gib=max(shared_peak,peak()))

    if pilot3 or pilot5:
        np.testing.assert_array_equal(train.used, np.load(prior/'training_cells.npy'))
        from diagnose_p2 import evaluate_checkpoints
        rows = [json.loads(line) for line in (OUT/'metrics.jsonl').read_text().splitlines()]
        logs = {r['step']:r for r in rows if r['event']=='ssa'}
        validation = [tuple(t.cuda() for t in item[:5]) for item in cache[256:]]
        evaluate_checkpoints(validation, logs, OUT, scale, film=pilot5, dna_only=pilot8)
        record('diagnostics_done', identical_draws=True, identical_initialization=True)
        if pilot7:
            from audit_p6 import audit
            audit(validation, scale, OUT, dna_only=pilot8)
            record('audit_done', gpu_hours=now()/3600, peak_gib=max(shared_peak,peak()))
        import subprocess
        if pilot6:
            return
        script = 'compare_p5.py' if pilot5 else 'compare_p3.py'
        with (OUT/'comparison.md').open('w') as report:
            subprocess.run([sys.executable, script, str(OUT)], cwd=OUT.parent,
                           stdout=report, check=True)


if __name__ == '__main__':
    main()
