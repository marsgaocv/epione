# SSA integration survey: where Simplified Sparse Attention can enter ACESO

Status: analysis only; the baseline architecture is unchanged. Measured numbers come from T1
(`slurm/gpu_debug.sbatch`) and the read-only profile (`slurm/profile_trunk.sbatch`), both on 1× L40S
with synthetic input. Analytic FLOP counts are forward-only, 1 window, and ignore norms and elementwise ops.

## 1. Data path of the ACESO-sparse decoder (one 524,288-bp window)

| Stage | Module (alphagenome_pytorch / epione) | Resolution | Shape | Analytic fwd FLOP |
|---|---|---|---|---|
| DNA embedder | `encoder.dna_embedder`: conv k15 4→768, ConvBlock k5 768→768 | 1 bp | [1, 768, 524288] | ~3.1 T |
| Encoder down path | 6 × `DownResBlock` (2 × k5 conv each), avg-pool ×2 after each | 2 → 64 bp, 896 → 1536 ch | → [1, 1536, 4096] | ~10.1 T |
| Organism embedding | `organism_embed` (mouse = 1), added | 128 bp | [1, 4096, 1536] | – |
| **Transformer tower** | 9 blocks: `pair_update` (even blocks), `attn_bias`, `mha`, `mlp` | **128 bp, S = 4,096 tokens** | [1, 4096, 1536] | ~1.8 T total |
| ↳ attention core | QKᵀ, + pair bias, tanh soft-cap 5, softmax, AV | 128 bp | logits [1, 8, 4096, 4096] fp32 | ~0.78 T (≈ 86 G/block) |
| ↳ projections | q 1536→8×128, k 1536→128, v 1536→192 (multi-query), out 8×192→1536 | | | ~0.33 T |
| ↳ MLP | 1536 → 3072 → 1536, ReLU | | | ~0.70 T |
| ↳ pair path | `SequenceToPairBlock` (mean-pool ×16), `RowAttentionBlock`, pair MLP | **2,048 bp, 256 × 256 × 128** | [1, 256, 256, 128] | small (< 0.1 T) |
| Crop | ACESO crops the trunk to target + 2 × 8,192 bp (`_alphagenome.py:178`) | 128 bp | [1, 1536, 1664] | – |
| Decoder (U-net) | 7 × `UpResBlock` with encoder skips, 64 → 1 bp | 1 bp at the end | [1, 768, 212992] | ~6 T |
| Output embedders | `embedder_128bp`, `embedder_1bp` (1,536 ch at 1 bp) | 1 bp | [1, 1536, 212992] → crop 196,608 | (in profile) |
| Pool + read-out | avg-pool 32 → 6,144 bins; `cell_state_to_conv` hypernetwork → per-cell 1×1 conv, softplus | 32 bp | [1, 6144, n_cells] | small |

Adapters: LoRA (rank 8) on `q_proj`, `v_proj`, `mlp.fc1`, `mlp.fc2`; LoCon on encoder, decoder and embedder
convolutions; read-out trainable; about 4.65 M trainable parameters. The tower is gradient-checkpointed per
block during training (`_alphagenome.py:151-156`, `:179-184`).

## 2. Attention in AlphaGenome (`alphagenome_pytorch/attention.py:137`, `MHABlock`)
- **Multi-query:** 8 query heads of dim 128, one shared K (128) and one shared V (192). q and k are LayerNormed, then RoPE
  (max distance 8,192).
- **Bidirectional:** there is no causal mask, and every token attends to all 4,096 tokens (the full 524 kb).
- **Additive pair bias:** `AttentionBiasBlock` projects the 256 × 256 pair representation to 8 heads and
  `repeat_interleave`s it 16 × 16. The bias is therefore **piecewise constant on 16-token (2,048 bp) tiles**.
  The pair representation is updated in blocks 0, 2, 4, 6, 8 from the token stream (pooled 16×).
- **Logit soft-cap:** `tanh(x / 5) * 5` before softmax. Logits are computed in fp32 and materialized densely
  ([B, 8, S, S], 512 MiB per block in fp32, plus the bias tensor of the same size). No fused kernel is used.

## 3. SSA vs. this attention: compatibility checklist
| SSA assumption (LLM decoding) | ACESO/AlphaGenome reality | Consequence |
|---|---|---|
| causal, decode-time query over a KV cache | bidirectional encoder, all queries at once (prefill-like) | the decode kernel does not apply directly; the relevant path is SSA's sparse prefill/selection logic |
| gist tokens learned per chunk via continued pre-training | frozen trunk, only LoRA/LoCon trainable | gist tokens would need trainable summary vectors, or a parameter-free summary (e.g. the mean-pooled 16-token tiles the pair path already computes) |
| no attention bias | dense additive pair bias + tanh soft-cap | the kernel must support a per-(query tile, key tile) bias and a soft-cap. The bias is tile-constant, so a block-sparse kernel can add one scalar per head per (q-tile, k-tile) |
| GQA groups | multi-query (1 KV head) | simplest case: one selection per query tile shared by all 8 heads, or per-head selection over a shared K |
| chunk size is a hyperparameter | natural chunk = 16 tokens = 2,048 bp = one pair-grid cell | aligning SSA chunks with the pair grid keeps the bias exact and gives chunk summaries for free |

## 4. Candidate integration points (no code changed yet)
1. **Replace the attention core inside `MHABlock`** (q/k/v projections, norms, RoPE and LoRA unchanged):
   selection over 256 key chunks of 16 tokens per query tile, attending only to the top-k chunks (plus a local
   window), with the tile bias added per chunk. This is the most faithful drop-in, and the pretrained projections and
   LoRA stay valid. Hook: `ag.tower.blocks[i]["mha"]`, called through `ag.tower._forward_block`, from
   `AlphaGenomeScooby.lower/upper`.
2. **Selective per block:** sparse attention in some blocks only (e.g. odd blocks without pair update), keeping dense
   attention where the pair representation is refreshed.
3. **Use the pair representation as the selector:** the 256 × 256 pair logits already score chunk–chunk
   relevance; SSA's top-k selection could be driven by the bias itself (no new parameters).
4. **Longer context:** if attention memory, not FLOPs, is the binding constraint, SSA's value may be enabling longer
   inputs (more tokens) rather than speed. Note the encoder/decoder conv cost scales linearly with length too.

## 5. Computational bottlenecks
Analytic estimate (forward): the convolutional encoder (~13 T) and decoder (~6 T) account for about 90% of FLOPs. The
tower is ~9%, and its attention core about 4%. **If wall time follows FLOPs, sparsifying tower attention alone
yields a small end-to-end speed-up**; the expected benefits are attention memory (dense fp32 S×S logits and bias)
and long-range modelling quality rather than throughput. Section 6 holds the measured values that confirm or
refute this.

## 6. Measured (T1 + profile, L40S)
_(filled in from job outputs)_

## 7. Open questions for the design phase
- Does SSA's sparse-prefill kernel support an additive per-tile bias and a logit soft-cap? Otherwise use a
  FlexAttention/Triton block-sparse prototype first, then port to the SSA kernel.
- Fidelity check before any training: dense vs sparse attention outputs on the frozen trunk (per-block relative error,
  final 6,144-bin profile correlation) for top-k ∈ {16, 32, 64} of 256 chunks.
- Whether to keep the published LoRA weights (warm start) or retrain adapters with sparse attention.
