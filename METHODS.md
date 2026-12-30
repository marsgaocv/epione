# How SSA entered ACESO

Historical designs. “Active” means a design remains relevant to interpretation. All directions remain provisional. Pilot links open the evidence in the dashboard.

## ACESO and reference priors

- Status: adopted
- Parent: none

The cell-conditioned readout already maps DNA features to accessibility. [E1 and E2](experiments/integration/README.md#e1) separate published-checkpoint performance from the ability to resume training. Stage A step 14,500 provided the early frozen baseline. Axis-Contrast step 4,000 provided the stronger developmental comparator. The published model name “ACESO-sparse” predates the SSA changes here.

[Residual controls](experiments/residual/README.md#r0) asked how much a label or reference alone buys. R0 added predicted deviations after training. R1 learned a positive multiplier on a leave-one-out type mean, initialized at unity. R2 varied representations and label availability. R3 replaced the type mean with a neighbor prior. C1 masked context to test reliance on flanks. Pseudobulk improvements could coexist with weak within-type gains, motivating separate cell and stage contrasts.

## Gated SSA adapter

- Status: active
- Parent: [ACESO and reference priors](#aceso-and-reference-priors)

[P1–P2](experiments/integration/README.md#p1) tested whether a cell could select useful DNA blocks after a frozen trunk. The [adapter](research/ssa_aceso/pilot/adapter.py) groups 6,144 bins into 96 blocks of 64. Four heads attend to learned pooled keys and values for all blocks. Mean head scores also select four blocks for separate token attention. The two outputs are added, projected and scaled by a zero-initialized gate before the frozen readout's softplus. One correction initially covers 2,048 bp. The adapter cannot access extra flanks or avoid the original trunk cost.

Fixed cells and then resampling gave nearly identical selections across cells. The P2 permutation diagnostic traced this to a dominant DNA query.

## Balanced queries and FiLM

- Status: active
- Parent: [Gated SSA adapter](#gated-ssa-adapter)

[P3–P5](experiments/integration/README.md#p3) normalized the DNA and cell projections separately, calibrated their sum on training data and removed the cell term in B-SSA as a control. FiLM then multiplied normalized DNA by one plus a zero-initialized cell projection before adding normalized cell state. This allowed interactions, but gamma barely moved.

[P6–P9](experiments/integration/README.md#p6) lowered AdamW epsilon from 10⁻⁸ to 10⁻¹² first for gamma, then for every adapter tensor except the gate. Actual update measurements and permutations showed that stronger modulation changed many routes with a small logit effect. P8 removed cell input under the new optimizer. P9 tested whether a local MLP or dense alternative could explain the gain. Both weakened attribution to sparse retrieval.

## Stage contrast and readout controls

- Status: active
- Parent: [Balanced queries and FiLM](#balanced-queries-and-film)

[P10 and P11](experiments/integration/README.md#p10) moved to measured developmental changes because pooled ATAC could hide conditioning failures. P11-A paired stages within type on half the visits in expectation and added insertion-weighted KL of early/late shares per 1,024 bp, scaled to ATAC loss with detached weights. P11-B introduced four modulation factors per 32 bp bin to overcome the block-constant update. P11-C combined both. Swapping indices across stages failed to show a consistent advantage for the assigned routes.

[P12–P15](experiments/mouse_training/README.md#p12) separated discrete selection from continuous conditioning. P12 kept FiLM weights but shared DNA-selected indices. P13 trained the readout alone or jointly, where the gate stayed tiny. P14 froze the trained readout to give SSA a separate phase. P15 spent those steps on the readout instead. The readout explained most of the developmental gain.

## Fused dense backbone

- Status: adopted
- Parent: [ACESO and reference priors](#aceso-and-reference-priors)

[P16–P18](experiments/ssa_aceso/README.md#p16) moved inside all nine Transformer layers to address compute directly. A tiled kernel indexes the compact 16 × 16 repeated bias, retains soft-capping and avoids materializing the dense score matrix. BF16 products and FP32 score operations can differ numerically from Original. Compare to Original for implementation gains and to fused dense for incremental sparsity gains. The encoder set peak allocation.

## DNA-routed backbone SSA

- Status: active
- Parent: [Fused dense backbone](#fused-dense-backbone)

For each head and 64-query block, rank chunks by scaled mean post-RoPE query–key dot product plus mean bias. Attend to selected raw tokens and one mean key/value per remaining chunk. Weight each summary by 64 after soft-capping to retain its multiplicity. At 12.5% of 4,096 tokens this keeps eight chunks and 56 summaries. Cell state still enters the readout.

[P19–P23](experiments/ssa_aceso/README.md#p19) removed summaries, randomized selection, disabled attention and compared local windows with and without summaries. Distance masking identified sensitive bins, then signal matching exposed limited overlap. Content selection improved approximation at matched budgets. [P24–P25](experiments/ssa_aceso/README.md#p24) moved to Axis and fixed a genomic comparison. Closeness to dense did not order the biological endpoints consistently.

## Extended context and LoRA

- Status: active
- Parent: [DNA-routed backbone SSA](#dna-routed-backbone-ssa)

[P26–P28](experiments/context/README.md#p26) doubled tokens from 4,096 to 8,192 using native rotary positions and a larger pair grid. The target crop stayed fixed. Keeping the fraction doubles the raw budget. Keeping eight chunks halves the fraction. Readout-only adaptation cached backbone outputs. Adding 72 Transformer LoRA tensors cached only encoder features and skips, so attention ran during training. This partly restored developmental calibration versus readout-only fitting at a small ATAC correlation cost.

[P29–P30](experiments/ssa_aceso/README.md#p29) traced much of the apparent training speedup to per-head graph reconstruction. Fusing both backward paths reduced the gap. Gradients cover selected tokens, pooled summaries and bias conditional on fixed discrete selections.

## Alternative routes for variant effects

- Status: active
- Parent: [DNA-routed backbone SSA](#dna-routed-backbone-ssa)

[P31-B–F](experiments/human/README.md#p31b) separated signed allele effects, variant screening and state ranking. Near ties motivated [P32–P36](experiments/human/README.md#p32). C0 keeps the original route. C1–C3 replace ranks 8→9, 8→10 or 7→9 on both alleles using each allele's own scores. An oracle chooses the lowest-error candidate after seeing Original. Transferring choices from dense-scored neighbors tested predictability. Within-age, swapped-pair and bias controls weakened evidence for state-specific transfer.

[P39](experiments/human/README.md#p39) restricted swaps to the final layer and then the central output. [P41](experiments/variant/README.md#p41) shared the prefix, evaluated the alternatives in tiles and restricted decoding to needed positions. It recovered the local outputs cheaply. P42–P43 switched from approximating Original to matching measured directions. Shared choices exhausted the observed direction opportunity in this candidate set.

## Replicate-based mouse selection

- Status: active
- Parent: [Alternative routes for variant effects](#alternative-routes-for-variant-effects)

[P46](experiments/mouse/README.md#p46) replaced the dense target with measured mouse ATAC. R1 supplied labels to choose one route per locus or one per locus and type–stage group. R2 measured transfer. This separates the selection and scoring replicates while retaining the same loci. A new locus without R1 measurements has no selection rule in this design.
