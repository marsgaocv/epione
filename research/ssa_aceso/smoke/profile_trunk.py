"""Read-only profile of the unmodified ACESO-sparse decoder (AlphaGenome trunk + adapters + scooby read-out).

Purpose: locate the compute/memory bottlenecks before designing the SSA integration. Synthetic input only
(random 524,288-bp one-hot, random unit cell states); no data records. The model code is NOT modified: timing
uses forward pre/post hooks with CUDA events, and torch.profiler for the forward+backward op breakdown.

Outputs (stdout + --out JSON):
  1. forward (no_grad, bf16 autocast, no checkpointing): CUDA ms per component -- encoder, each tower block's
     pair_update / attn_bias / mha (split into q/k/v/out projections vs attention core) / mlp, decoder,
     embedders, read-out -- and peak memory
  2. forward+backward (train mode, trainable adapters only, as in training): CUDA time share by op category
     (convolution, matmul, softmax/attention elementwise, norm, other) and peak memory
"""
import argparse, json, os, time
from collections import defaultdict
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=int, default=64, help="nuclei per window (training uses 64)")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--out", default=None)
a = ap.parse_args()

from huggingface_hub import hf_hub_download
from epione.models import aceso

dev = torch.device("cuda")
torch.manual_seed(0)
agw = hf_hub_download(os.environ.get("AG_REPO", "gtca/alphagenome_pytorch"), "model_all_folds.safetensors",
                      revision=os.environ.get("AG_REVISION"))
model = aceso.build_decoder(512, device=dev, backbone="alphagenome", checkpoint=agw)
ag = model.ag
L = 524288
seq = torch.nn.functional.one_hot(torch.randint(0, 4, (1, L)), 4).permute(0, 2, 1).float().to(dev)
z = torch.nn.functional.normalize(torch.randn(1, a.cells, 512), dim=-1).to(dev)
report = {"gpu": torch.cuda.get_device_name(0), "cells": a.cells, "input_bp": L}

# ---------------------------------------------------------------- 1. forward, per component (hooks)
targets = {}
for name, mod in model.named_modules():
    short = name.removeprefix("ag.")
    if short in ("encoder", "decoder", "embedder_128bp", "embedder_1bp", "cell_state_to_conv") or \
       (short.startswith("tower.blocks.") and short.count(".") == 3 and
        short.split(".")[-1] in ("pair_update", "attn_bias", "mha", "mlp")) or \
       (short.startswith("tower.blocks.") and short.endswith(("mha.q_proj", "mha.k_proj", "mha.v_proj",
                                                               "mha.linear_embedding"))):
        targets[short] = mod
events = defaultdict(list)


def pre(name):
    def f(mod, inp):
        e = torch.cuda.Event(enable_timing=True); e.record(); events[name].append([e, None])
    return f


def post(name):
    def f(mod, inp, out):
        e = torch.cuda.Event(enable_timing=True); e.record(); events[name][-1][1] = e
    return f


handles = [m.register_forward_pre_hook(pre(n)) for n, m in targets.items()] + \
          [m.register_forward_hook(post(n)) for n, m in targets.items()]
ag.tower.gradient_checkpointing = False
model.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    model(seq, z)                                   # warm-up
    torch.cuda.synchronize(); events.clear(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(a.repeats):
        model(seq, z)
    torch.cuda.synchronize()
fwd_ms = (time.time() - t0) / a.repeats * 1e3
for h in handles:
    h.remove()
ms = {n: sum(s.elapsed_time(e) for s, e in v if e is not None) / a.repeats for n, v in events.items()}

agg = defaultdict(float)
for n, v in ms.items():
    if n.startswith("tower.blocks."):
        part = n.split(".", 3)[3]
        agg[f"tower.{part}"] += v
    else:
        agg[n] += v
proj = sum(agg.pop(f"tower.mha.{p}", 0.0) for p in ("q_proj", "k_proj", "v_proj", "linear_embedding"))
agg["tower.mha.projections"] = proj
agg["tower.mha.core(qk,bias,softcap,softmax,av,norms,rope)"] = agg.pop("tower.mha", 0.0) - proj
accounted = sum(agg.values())
agg["other(crop,pool,readout conv,...)"] = fwd_ms - accounted
report["forward_ms_total"] = fwd_ms
report["forward_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
report["forward_ms_by_component"] = dict(sorted(agg.items(), key=lambda kv: -kv[1]))
print(f"\n== forward (no_grad, bf16), {a.cells} cells: {fwd_ms:.0f} ms/window, peak "
      f"{report['forward_peak_gib']:.1f} GiB")
for k, v in report["forward_ms_by_component"].items():
    print(f"  {k:58s} {v:8.1f} ms  {100 * v / fwd_ms:5.1f}%")

# ---------------------------------------------------------------- 2. forward+backward, op categories
ag.tower.gradient_checkpointing = True                # as in training
model.train()
from torch.profiler import profile, ProfilerActivity


def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(seq, z).float().mean()
    loss.backward()
    model.zero_grad(set_to_none=True)


step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
t0 = time.time(); step(); torch.cuda.synchronize(); fb_ms = (time.time() - t0) * 1e3
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    step(); torch.cuda.synchronize()
cats = defaultdict(float)
for ev in prof.key_averages():
    t = ev.self_device_time_total if hasattr(ev, "self_device_time_total") else ev.self_cuda_time_total
    k = ev.key.lower()
    if "conv" in k or "cudnn" in k or "implicit" in k or "wgrad" in k or "dgrad" in k:
        c = "convolution"
    elif any(s in k for s in ("gemm", "matmul", "aten::mm", "bmm", "addmm", "cutlass", "sm80_xmma", "sm90", "ampere")):
        c = "matmul"
    elif any(s in k for s in ("softmax", "tanh")):
        c = "softmax/softcap"
    elif any(s in k for s in ("norm", "rsqrt", "var", "mean")):
        c = "norm/reductions"
    else:
        c = "other elementwise/copy"
    cats[c] += t / 1e3
tot = sum(cats.values())
report["fwd_bwd_ms"] = fb_ms
report["fwd_bwd_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
report["fwd_bwd_cuda_ms_by_category"] = dict(sorted(cats.items(), key=lambda kv: -kv[1]))
print(f"\n== forward+backward (train, grad ckpt, bf16): {fb_ms:.0f} ms/window, peak {report['fwd_bwd_peak_gib']:.1f} GiB")
for k, v in report["fwd_bwd_cuda_ms_by_category"].items():
    print(f"  {k:30s} {v:8.1f} ms  {100 * v / tot:5.1f}%")
print("\n  top CUDA kernels:")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12, max_name_column_width=70))

if a.out:
    json.dump(report, open(a.out, "w"), indent=1)
    print("wrote", a.out)
