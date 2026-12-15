"""T1: build the ACESO-sparse decoder (AlphaGenome trunk + LoRA/LoCon + scooby read-out), load a published
checkpoint, and run one full-length forward on a synthetic input. No data records are used.

Checks: checkpoint keys all match the model (no unexpected keys; missing keys are frozen-trunk only), output
shape [1, 6144, n_cells], finite and positive (softplus); logs peak GPU memory and wall time. Also times one
forward+backward through the trainable adapters, the cost that sets the training budget.
"""
import argparse, os, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=f"{os.environ.get('ACESO_WEIGHTS')}/aceso_sparse/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt")
ap.add_argument("--cells", type=int, default=8)
ap.add_argument("--no-backward", action="store_true")
a = ap.parse_args()

from huggingface_hub import hf_hub_download
from epione.models import aceso

dev = torch.device("cuda")
torch.manual_seed(0)
agw = hf_hub_download(os.environ.get("AG_REPO", "gtca/alphagenome_pytorch"), "model_all_folds.safetensors",
                      revision=os.environ.get("AG_REVISION"))
t = time.time()
model = aceso.build_decoder(512, device=dev, backbone="alphagenome", checkpoint=agw)
print(f"model built in {time.time()-t:.0f}s; trainable params "
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} (training log: 4,648,801)", flush=True)
ok = True

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
res = model.load_state_dict(ck["model"], strict=False)
bad_missing = [k for k in res.missing_keys if "lora_" in k or "locon_" in k or "cell_state_to_conv" in k]
print(f"checkpoint step {ck.get('step')}, tensors {len(ck['model'])}; unexpected {len(res.unexpected_keys)}; "
      f"missing trainable {len(bad_missing)}", flush=True)
ok &= not res.unexpected_keys and not bad_missing

L = 524288
seq = torch.nn.functional.one_hot(torch.randint(0, 4, (1, L)), 4).permute(0, 2, 1).float().to(dev)
z = torch.nn.functional.normalize(torch.randn(1, a.cells, 512), dim=-1).to(dev)   # [B, n_cells, 512]

model.eval()
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(seq, z)
torch.cuda.synchronize()
print(f"forward: out {tuple(out.shape)} {out.dtype}, {time.time()-t:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, "
      f"mean {out.float().mean().item():.4g}", flush=True)
ok &= tuple(out.shape) == (1, 6144, a.cells) and bool(torch.isfinite(out).all()) and bool((out >= 0).all())

if not a.no_backward:
    model.train()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(seq, z).float().mean()
    loss.backward()
    torch.cuda.synchronize()
    g = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    print(f"fwd+bwd: {time.time()-t:.1f}s, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, "
          f"{len(g)} trainable tensors got grads", flush=True)
    ok &= len(g) > 0 and all(torch.isfinite(x).all() for x in g)

print("PASS trunk_forward" if ok else "FAIL trunk_forward")
sys.exit(0 if ok else 1)
