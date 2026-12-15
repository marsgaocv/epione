"""Environment check (T0 with --cpu, T1 on a GPU node).

Prints versions, verifies imports the decoder needs, and on GPU: device info, a bf16 matmul, and a JIT-compiled
CUDA extension via torch.utils.cpp_extension (the build path SSA's kernels use; needs `ml cuda/12.4.0`).
"""
import argparse, importlib, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--skip-jit", action="store_true")
a = ap.parse_args()
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


print("python", sys.version.split()[0], sys.executable)
site = os.environ.get("EPIONE_ROOT")
if site:  # the archived scripts put these on sys.path
    sys.path.insert(0, f"{site}/external/scooby-dbfe6cd")
for mod in ["torch", "triton", "numpy", "pandas", "scipy", "anndata", "pysam", "pyfaidx", "pyarrow", "safetensors",
            "huggingface_hub", "peft", "einops", "alphagenome_pytorch", "epione", "epione.models.aceso",
            "epione.models.scooby", "scooby.utils.utils"]:
    try:
        m = importlib.import_module(mod)
        check(True, f"import {mod} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        check(False, f"import {mod}: {type(e).__name__}: {e}")

import torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
import epione
check(os.path.realpath(epione.__file__).startswith(os.path.realpath(os.environ.get("ACESO_REPO", "/nonexistent"))),
      f"epione imported from working repo: {epione.__file__}")

if not a.cpu:
    check(torch.cuda.is_available(), "CUDA available")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"device {p.name}, cc {p.major}.{p.minor}, {p.total_memory/2**30:.1f} GiB, n={torch.cuda.device_count()}")
        x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):                                   # warm-up: cuBLAS handle/heuristics
            y = x @ x
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
        tf = 20 * 2 * 4096**3 / (time.time() - t) / 1e12
        check(torch.isfinite(y).all().item(), f"bf16 matmul finite ({tf:.0f} TFLOP/s)")
        if not a.skip_jit:
            try:
                from torch.utils.cpp_extension import load_inline
                cuda_src = r"""
                __global__ void add1(float* x, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]+=1.f;}
                torch::Tensor add_one(torch::Tensor x){auto y=x.clone(); int n=y.numel();
                  add1<<<(n+255)/256,256>>>(y.data_ptr<float>(), n); return y;}"""
                ext = load_inline("aceso_jit_probe", cpp_sources="torch::Tensor add_one(torch::Tensor x);",
                                  cuda_sources=cuda_src, functions=["add_one"], verbose=False)
                z = ext.add_one(torch.zeros(1000, device="cuda"))
                check(bool((z == 1).all()), "JIT CUDA extension builds and runs (SSA kernel build path)")
            except Exception as e:  # noqa: BLE001
                check(False, f"JIT CUDA extension: {type(e).__name__}: {str(e)[:300]}")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
