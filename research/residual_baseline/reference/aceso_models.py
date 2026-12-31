"""Model registry + loader for the Fig 3 analyses (one argument swaps the model).

Every Fig 3 analysis script takes ``--model <name>``; names are defined here only. The loader is the one used by
gse205117/merfish_frag/01_generate.py (same build, same strict key checks), plus a CPU path for Flashzoi:

CPU path (``device='cpu'``). Flashzoi's attention is flash_attn's MHA (fused Wqkv, rotary embeddings, 8 query /
4 key-value heads), whose kernels (flash attention, triton rotary) are CUDA-only. ``cpu_attention`` swaps, inside
each MHA, only the kernels for flash_attn's own pure-torch reference implementations of the same operations:
  FlashCrossAttention -> flash_attn.modules.mha.CrossAttention (same softmax_scale; GQA by repeating kv heads)
  triton rotary       -> flash_attn.layers.rotary.apply_rotary_emb_torch (same cos/sin cache, non-interleaved)
Weights, projections and the rest of the network are untouched. The CPU path runs in fp32 (the GPU runs bf16
autocast), so values differ at bf16 rounding level; ``check_cpu.py`` measures this against the GPU per-window
totals of the MERFISH generator (merfish_frag/sum/S.npy) before any CPU result is used.

Models (``MODELS``): the Flashzoi paper model and its within-type fine-tune, the AlphaGenome 32 bp checkpoints,
and the AlphaGenome 1 bp model (pending: training in gse205117/scooby/ag1bp, not loadable here until it is done;
1 bp claims are made only with it).
"""
from __future__ import annotations

import os, sys
import numpy as np

ROOT = os.environ.get("EPIONE_ROOT", "/scratch/users/steorra/analysis/25_epione")
G = f"{ROOT}/gse205117"
FA_MM10 = f"{ROOT}/genome/mm10/mm10.fa"
S1 = f"{G}/scgpt/stage1_ft160k_mixed"
for p in (f"{ROOT}/external/scooby-dbfe6cd", f"{ROOT}/epione_dev/wt/aceso"):
    if p not in sys.path:
        sys.path.insert(0, p)

MODELS = {
    # ACESO v2. NOT loadable through `build_aceso_decoder` below: v2 is a different class
    # (`ACESOv2`, defined in aceso/stage2_v2.py) with a 516-d cell state -- 512 z plus two named
    # axes as (score, mask) channels -- and a second read-out head for RNA. `load()` special-cases
    # it. Its z must come from the v2 stage-1 encoder: v1 z is a different space and mixing the two
    # produces numbers that mean nothing.
    "aceso_v2_s12k": (f"{ROOT}/aceso/runs/s2_v2/stageA_final.pt",
                 "ACESO v2, first stage-2 run, step 12,000 (w_rna 1)", 32),
    "aceso_v2_C2": (f"{ROOT}/aceso/runs/s2_E/last.pt",
                 "ACESO v2 stage C2: joint fine-tune of both heads and adapters (stopped ~step 4,250)", 32),
    "aceso_v2_C1": (f"{ROOT}/aceso/runs/s2_D/C1_best.pt",
                 "ACESO v2 stage C1: stage B final + RNA read-out retrained with cell-type targets", 32),
    "aceso_v2_C": (f"{ROOT}/aceso/runs/s2_C/final_step7937.pt",
                 "ACESO v2 stage B (dense group targets + between-type contrast), final step 7,937", 32),
    "aceso_v2_C5k": (f"{ROOT}/aceso/runs/s2_C/step5000.pt",
                 "ACESO v2 stage B (dense group targets + between-type contrast), step 5,000", 32),
    "aceso_v2_A14k": (f"{ROOT}/aceso/runs/s2_v4/last_step14000.pt",
                 "ACESO v2 stage A, two heads, step 14,000 (w_rna 1e-5)", 32),
    "aceso_v2": (f"{ROOT}/aceso/runs/s2_v4/best_step4750.pt",
                 "ACESO v2 (AlphaGenome 32 bp trunk, 516-d cell state, ATAC + RNA heads)", 32),
    "flz_heart_s8000": (f"{ROOT}/paper/fig3/results/ckpt/flz_heart_step8000.pt",
                        "ACESO heart production, fixed step 8000 (trained on GSE205117 + GSE280587)", 32),
    # name: (checkpoint, short label for captions, resolution)
    "flz_final": (f"{G}/aceso_dec/ckpt_snap/flz_molora2spec_ft160k_mixed.final.pt",
                  "ACESO-Flashzoi (MoLoRA + spec loss, step 9,250; = MERFISH synthetic fragments)", 32),
    "flz_within": (f"{G}/aceso_dec/ckpt_snap/flz_molora2spec_within_ft160k_mixed.sel.pt",
                   "ACESO-Flashzoi + within-type fine-tune (selected step 8,000)", 32),
    "ag32_molora": (f"{G}/scooby/ag1bp/init/ag_molora2spec_ft160k_mixed.s8250.pt",
                    "ACESO-AlphaGenome 32 bp (MoLoRA + spec loss, step 8,250)", 32),
    "ag32_scooby": (f"{G}/scooby/ag1bp/init/ag_scooby_ft160k_mixed.s14500.pt",
                    "AlphaGenome + scooby read-out 32 bp (M32, step 14,500)", 32),
    # stage B (within-type contrast fine-tune) of the linear read-out; BENCHMARK_PROTOCOL B15/B16.
    # Interim snapshots, scored before the runs end: step 1,000 of a run capped at 3,000 (AlphaGenome) / 8,000 (Flashzoi).
    # selected snapshot of the AlphaGenome stage-B run (B15/B16): highest fold4 within-type pooled r of
    # {1,000: 0.5402; 2,000: 0.5776; 3,000: 0.5894}, against stage A's 0.5116.
    "ag32_scooby_within": (f"{G}/aceso_dec/ckpt_snap/ag_scooby_within_ft160k_mixed.sel.pt",
                           "ACESO AlphaGenome + linear read-out + within-type fine-tune (selected step 3,000)", 32),
    # R3 / H14 (conditioning_pilot/r3_axis_contrast, PREREG 801033f7...): stage-B recipe with --within-axes G2M,wPC1,wPC2,
    # step 3,000 snapshot (compared against ag32_scooby_within = the stage-only step-3,000 snapshot).
    "ag32_scooby_axes": (f"{G}/scooby/runs/ag_scooby_axes_ft160k_mixed/step3000.pt",
                         "ACESO AlphaGenome + linear read-out + within-type contrast along stage, G2M, wPC1, wPC2 (R3 arm AX, step 3,000)", 32),
    # B16h (2026-10-30): final selection over the full 8,000-step run (fold4 within-type pooled r: 1k 0.540, 2k 0.578,
    # 3k 0.589, 4k 0.578, 5k 0.582, 6k 0.591, 7k 0.584, 8k 0.587) = step 6,000. The step-3,000 row above is kept as the
    # superseded selection and as the R3 control; both are reported.
    "ag32_scooby_within_sel": (f"{G}/aceso_dec/ckpt_snap/ag_scooby_within_ft160k_mixed.sel8000.pt",
                               "ACESO AlphaGenome + linear read-out + within-type fine-tune (final selection, step 6,000 of 8,000)", 32),
    # R3b (conditioning_pilot/r3_axis_contrast PREREG amendment R3b): 8,000-step axis-contrast arms, step-6,000 snapshots
    "ag32_scooby_axesu_s6000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step6000.pt",
                                "ACESO AlphaGenome + linear + within-type contrast, uniform over stage/G2M/wPC1/wPC2 (R3b AX-u8k, step 6,000)", 32),
    "ag32_scooby_axesw_s6000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step6000.pt",
                                "ACESO AlphaGenome + linear + within-type contrast, stage share 0.5 (R3b AX-w8k, step 6,000)", 32),
    "ag32_scooby_axesu_s1000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step1000.pt", "R3b AX-u8k interim, step 1,000 (early read, B16-style)", 32),
    "ag32_scooby_axesw_s1000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step1000.pt", "R3b AX-w8k interim, step 1,000 (early read, B16-style)", 32),
    "ag32_scooby_axesu_s2000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step2000.pt", "R3b AX-u8k interim, step 2,000", 32),
    "ag32_scooby_axesw_s2000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step2000.pt", "R3b AX-w8k interim, step 2,000", 32),
    "ag32_scooby_within_s2000": (f"{G}/scooby/runs/ag_scooby_within_ft160k_mixed/step2000.pt", "stage-only stage B, step 2,000 (R3b comparator)", 32),
    "ag32_scooby_axesu_s3000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step3000.pt", "R3b AX-u8k interim, step 3,000", 32),
    "ag32_scooby_axesw_s3000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step3000.pt", "R3b AX-w8k interim, step 3,000", 32),
    "ag32_scooby_axesu_s4000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step4000.pt", "R3b AX-u8k snapshot, step 4,000", 32),
    "ag32_scooby_axesu_s8000": (f"{G}/scooby/runs/ag_scooby_axesu_ft160k_mixed/step8000.pt", "R3b AX-u8k snapshot, step 8,000", 32),
    "ag32_scooby_axesw_s4000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step4000.pt", "R3b AX-w8k snapshot, step 4,000", 32),
    "ag32_scooby_axesw_s8000": (f"{G}/scooby/runs/ag_scooby_axesw_ft160k_mixed/step8000.pt", "R3b AX-w8k snapshot, step 8,000", 32),
    "ag32_scooby_within_s4000": (f"{G}/scooby/runs/ag_scooby_within_ft160k_mixed/step4000.pt", "stage-only stage B, step 4,000 (R3b same-step comparator for AX-w)", 32),
    "ag32_molora_affine_s1000": (f"{G}/scooby/runs/ag_molora_affine_ft160k_mixed/step1000.pt", "R6 AFF: MoLoRA K=4/2blk, unconstrained affine gate, step 1,000", 32),
    "ag32_molora_affine_s2000": (f"{G}/scooby/runs/ag_molora_affine_ft160k_mixed/step2000.pt", "R6 AFF: MoLoRA K=4/2blk, unconstrained affine gate, step 2,000", 32),
    "ag32_molora_affine_s3000": (f"{G}/scooby/runs/ag_molora_affine_ft160k_mixed/step3000.pt", "R6 AFF: MoLoRA K=4/2blk, unconstrained affine gate, step 3,000", 32),
    "ag32_molora_affine_s4000": (f"{G}/scooby/runs/ag_molora_affine_ft160k_mixed/step4000.pt", "R6 AFF: MoLoRA K=4/2blk, unconstrained affine gate, step 4,000", 32),
    "ag32_molora_softmax_s1000": (f"{G}/scooby/runs/ag_molora_softmax_ft160k_mixed/step1000.pt", "R6 SM control: MoLoRA K=4/2blk, softmax gate, step 1,000", 32),
    "ag32_molora_softmax_s2000": (f"{G}/scooby/runs/ag_molora_softmax_ft160k_mixed/step2000.pt", "R6 SM control: MoLoRA K=4/2blk, softmax gate, step 2,000", 32),
    "ag32_molora_softmax_s3000": (f"{G}/scooby/runs/ag_molora_softmax_ft160k_mixed/step3000.pt", "R6 SM control: MoLoRA K=4/2blk, softmax gate, step 3,000", 32),
    "ag32_molora_softmax_s4000": (f"{G}/scooby/runs/ag_molora_softmax_ft160k_mixed/step4000.pt", "R6 SM control: MoLoRA K=4/2blk, softmax gate, step 4,000", 32),
    "ag32_scooby_within_s1000": (f"{G}/scooby/runs/ag_scooby_within_ft160k_mixed/step1000.pt",
                                 "ACESO AlphaGenome + linear read-out + within-type fine-tune (interim, step 1,000)", 32),
    "flz_scooby_within_s1000": (f"{G}/scooby/runs/flz_scooby_within_ft160k_mixed/step1000.pt",
                                "ACESO Flashzoi + linear read-out + within-type fine-tune (interim, step 1,000)", 32),
    # stage A of the same run: the Flashzoi linear read-out on ACESO's z (run DONE 2026-10-15 at ~21.4k steps,
    # best val_pearson_log 0.16162 at step 20,750). Scored so the stage-B row has its own paired comparator.
    "flz_scooby": (f"{G}/scooby/runs/flz_scooby_ft160k_mixed/best.pt",
                   "ACESO Flashzoi + linear read-out (stage A, step 20,750; checkpoint as saved, no BN statistics)", 32),
    "flz_scooby_bn": (f"{ROOT}/paper/fig3/results/ckpt/flz_scooby_ft160k_mixed.bnrecal.pt",
                      "ACESO Flashzoi + linear read-out (stage A, step 20,750; BN re-estimated)", 32),
    "scooby_bz": (f"{ROOT}/paper/fig3/results/ckpt/scooby_stage2_ft160k_mixed.bnrecal.pt",
                  "scooby (Borzoi + upstream scooby LoRA / read-out; same z; step 23,000; BN re-estimated)", 32),
    "scooby_bz_raw": (f"{G}/scooby/runs/stage2_ft160k_mixed/best.pt",
                      "scooby checkpoint as saved (no BN statistics; input of t0_bn_recal.py)", 32),
    "ag1bp": (f"{G}/scooby/ag1bp/runs/ag1bp_molora2spec_ft160k/best.pt",
              "ACESO-AlphaGenome 1 bp (MoLoRA; training)", 1),
    # experiment only (paper/fig4/PREREG_AMENDMENTS.md A4, E3): MoLoRA experts extended into the conv tower and the
    # lower transformer blocks, warm-started from flz_within. Never a default; labelled as an experiment everywhere.
    "flz_deep": (f"{ROOT}/paper/fig4/sharpness/runs/flz_deep_within/best.pt",
                 "ACESO-Flashzoi + lower-trunk-conditioned MoLoRA (experiment E3, stopped at 40 steps)", 32),
    "flz_deepgate": (f"{ROOT}/paper/fig4/sharpness/runs/flz_deepgate_within/eval.pt",
                     "ACESO-Flashzoi + lower-trunk conditioning + repaired gate (experiments E3+E4)", 32),
}
# The official ACESO model, i.e. the default for any script that does not name one explicitly.
# Changed 2026-11-05 from "flz_within" (Flashzoi + MoLoRA + within-type FT), which had been superseded TWICE
# since: first by the AlphaGenome linear read-out, then by its axis-contrast fine-tune. Leaving it stale was a
# silent-failure trap -- `h1_attribution.py` and `c3_predict.py` both take it as their --model default, so a run
# without an explicit --model would have produced a two-generations-old result under the name "ACESO".
# Protocol: BENCHMARK_PROTOCOL.md amendment B16i; card: aceso/MODEL_CARD.md.
FIG3_MODEL = "ag32_scooby_axesw_s4000"


def label(name: str) -> str:
    return MODELS[name][1]


def cpu_attention(model) -> int:
    """Replace flash_attn CUDA kernels by flash_attn's torch reference ops in every MHA of ``model``."""
    import torch
    from einops import rearrange  # noqa: F401  (flash_attn dependency)
    from flash_attn.modules.mha import MHA, CrossAttention, SelfAttention
    from flash_attn.layers.rotary import RotaryEmbedding, apply_rotary_emb_torch

    def rot_forward(self, qkv, kv=None, seqlen_offset=0, max_seqlen=None, num_heads_q=None):
        assert kv is not None and self.scale is None and seqlen_offset == 0
        seqlen = qkv.shape[1]
        self._update_cos_sin_cache(seqlen, device=qkv.device, dtype=qkv.dtype)
        cos, sin = self._cos_cached[:seqlen], self._sin_cached[:seqlen]
        q = apply_rotary_emb_torch(qkv, cos, sin, self.interleaved)
        k = apply_rotary_emb_torch(kv[:, :, 0], cos, sin, self.interleaved)
        return q, torch.stack([k, kv[:, :, 1]], dim=2)

    n = 0
    for m in model.modules():
        if isinstance(m, MHA):
            assert m.num_heads_kv != m.num_heads and not m.cross_attn and m.rotary_emb_dim > 0
            m.use_flash_attn = False
            m.inner_attn = SelfAttention(causal=False, softmax_scale=m.inner_attn.softmax_scale, attention_dropout=0.0)
            m.inner_cross_attn = CrossAttention(causal=False, softmax_scale=m.inner_cross_attn.softmax_scale,
                                                attention_dropout=0.0)
            m.rotary_emb.forward = rot_forward.__get__(m.rotary_emb, RotaryEmbedding)
            n += 1
    return n


def load(name: str, device: str = "cpu", emb_dim: int = 512):
    """-> (model in eval mode, checkpoint dict). Same build and key checks as merfish_frag/01_generate.py."""
    import torch
    from epione.models import aceso
    from epione.models.aceso._molora import MoLoRAConfig
    path = MODELS[name][0]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}: {path} does not exist yet")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if name.startswith("aceso_v2"):
        # built by the training script itself, so the class the figures use is the class that was
        # trained -- no second definition to drift
        import importlib.util
        spec = importlib.util.spec_from_file_location("_s2", f"{ROOT}/aceso/stage2_v2.py")
        _argv, sys.argv = sys.argv, ["stage2_v2.py", "--out", "/tmp/_unused"]
        s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
        sys.argv = _argv
        model = s2.make_model(ck.get("z_dim", 516), device, 0, train=False,
                              rna_head=True, freeze_trunk=True)
        model.load_state_dict(ck["model"], strict=False)
        return model.eval(), ck
    m = ck.get("molora") or {"decoder": "scooby", "backbone": "borzoi"}     # Borzoi stage2_* runs predate the args dict
    assert ck["emb_dim"] == emb_dim
    if m["decoder"] == "molora":
        model = aceso.build_aceso_decoder(emb_dim, MoLoRAConfig(n_experts=m["experts"], n_expert_blocks=m["expert_blocks"],
                                                                balance_weight=m["balance"], gate=m["gate"],
                                                                gate_tau=m["gate_tau"], balance=m["balance_mode"],
                                                                bias_rate=m["bias_rate"],
                                                                # lower-trunk conditioning (PREREG A4 / E3); absent
                                                                # from every checkpoint written before 2026-10-28
                                                                n_low_expert_blocks=m.get("low_expert_blocks", 0),
                                                                expert_conv_tower=m.get("expert_conv_tower", False),
                                                                # gate repair (PREREG A4 / E4); same, absent before
                                                                gate_topk=m.get("gate_topk", 0),
                                                                proto_sep_weight=m.get("proto_sep", 0.0),
                                                                proto_sep_margin=m.get("proto_sep_margin", 0.0),
                                                                # VQ-MoLoRA (survey P1); same, absent before
                                                                gate_mode=m.get("gate_mode", "softmax"),
                                                                codebook_ema=m.get("codebook_ema", 0.99),
                                                                commit_weight=m.get("commit_weight", 0.0),
                                                                dead_code_restart=m.get("dead_code_restart", 0),
                                                                dead_code_thresh=m.get("dead_code_thresh", 0.02),
                                                                learn_tau=m.get("learn_tau", False),
                                                                rotation_trick=m.get("rotation_trick", False)),
                                          device="cpu", train=False, backbone=m["backbone"])
    else:
        from epione.models.aceso._decoder import build_decoder
        model = build_decoder(emb_dim, device="cpu", train=False, backbone=m["backbone"])
    res = model.load_state_dict(ck["model"], strict=False)
    trainable = {n for n, p_ in model.named_parameters() if p_.requires_grad}
    assert not res.unexpected_keys and not trainable & set(res.missing_keys), (res.unexpected_keys[:3],)
    if m["backbone"] == "flashzoi" and device == "cpu":
        n = cpu_attention(model)
        print(f"[aceso_models] {name}: {n} flash_attn MHA modules on torch reference kernels (CPU, fp32)", flush=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[aceso_models] loaded {name} = {path} step {ck['step']} ({m['backbone']}, {m['decoder']})", flush=True)
    return model, ck


def merfish_z() -> np.ndarray:
    """stage-1 z of all 226,084 MERFISH cells (rows = merfish_frag/cells.tsv.gz order)"""
    return np.load(f"{S1}/z_merfish.npy").astype(np.float32)


def onehot_window(chrom: str, start: int, end: int, fasta: str = FA_MM10):
    """target window (196,608 bp) -> one-hot of the 524,288 bp model input (N-padded), as the generator"""
    import pysam
    from epione.models.aceso._predict import _window_onehot
    from epione.models.scooby._prepare import FLANK
    return _window_onehot(pysam.FastaFile(fasta), chrom, int(start), int(end), FLANK)


def seq_embeddings(model, x, device="cpu", rc=True):
    """one-hot (L x 4) -> list of trunk embeddings (forward, reverse strand). On CUDA bf16 autocast (as training)."""
    import torch, contextlib
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()
    xs = [x] + ([x[::-1, ::-1].copy()] if rc else [])
    out = []
    with ctx:
        for s in xs:
            out.append(model.forward_seq_to_emb(torch.from_numpy(np.ascontiguousarray(s))[None].permute(0, 2, 1).to(device)))
    return out


def lambdas(model, embs, Z, device="cpu"):
    """trunk embeddings + states (n x d) -> strand-averaged rates (bins x n), as merfish_frag window_lambda"""
    import torch, contextlib
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else contextlib.nullcontext()
    with ctx:
        p = model.forward_cell_embs_only(torch.as_tensor(Z)[None].to(device))
        o = model.forward_convs_on_emb(embs[0], *p).float()[0]
        if len(embs) > 1:
            o = (o + model.forward_convs_on_emb(embs[1], *p).float()[0].flip(0)) / 2
    return o
