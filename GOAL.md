# Epione research goal

## Objective

Provisional. Determine whether Simplified Sparse Attention (SSA) lets ACESO use more genomic context, choose useful sequence information for each cell state, and reduce the cost of biologically accurate predictions.

## Scope

Mouse single-cell ATAC, developmental contrasts, human regulatory variant effects and matched compute benchmarks. Dense-output agreement measures approximation. Observed ATAC, stage changes and external eQTLs assess different aspects of biological accuracy. A bulk tissue slope cannot establish the correct cell state. Repeated analyses of the same loci count as one source of evidence.

## Done when

Proposed. Resolve each question with a matched comparator, an agreed meaningful effect or acceptable loss, and uncertainty on independent evaluation units. Report negative results. Claims about practical savings require the full workload and the strongest available dense implementation.

### Manuscript assessment

**Candidates for review.** A matched fidelity and latency comparison from [P25](experiments/ssa_aceso/README.md#p25) with [P26 scaling](experiments/context/README.md#p26), plus [P31-E/F](experiments/human/README.md#p31e) showing robust recovery of top variants but less reliable state winners. Include the loss increase, calibration limits and [C3 validation](experiments/variant/README.md#p43). P46 is exploratory evidence for replicate transfer.

**Ablations and diagnostics.** [Residual priors](experiments/residual/README.md), [optimizer and permutation controls](experiments/integration/README.md#p6), [readout controls](experiments/mouse_training/README.md), [gist and distance controls](experiments/ssa_aceso/README.md#p19), [adaptation](experiments/context/README.md#p27), [backward fusion](experiments/ssa_aceso/README.md#p29) and [oracle localization](experiments/human/README.md#p39) explain which comparisons change the interpretation.

**Missing.** Independent biological evaluation beyond development folds and the single replicate pair, uncertainty across training seeds, state-resolved human truth, prespecified noninferiority margins and comparable full training costs. No result is marked manuscript-approved.

## Questions

### #1 Can SSA extend ACESO's genomic context?

**So far.** [P26](experiments/context/README.md#p26) demonstrates 1,048,576 bp inference with the same central target. Dense also fits. Both gain a little pooled ATAC correlation. Sparse predictions track the full dense output much better than they track the change caused by longer flanks. Developmental calibration worsens. [P27–P28](experiments/context/README.md#p27) narrow the dense advantage after adaptation and lack a short trained SSA arm. [C1](experiments/residual/README.md#c1) shows how a strong prior can hide flank sensitivity on a different task. Useful distal biology and a uniquely sparse extension remain open.

### #2 Does cell-conditioned routing improve biological prediction?

**So far.** The best direct signal is [P46](experiments/mouse/README.md#p46). Replicate-selected type–stage routes reduce centered error by about 0.5% versus a shared choice on the same regions in a second replicate. Stage-change correlation remains uncertain. [P1–P11](experiments/integration/README.md#p1) changed route sets substantially, but [P12–P15](experiments/mouse_training/README.md#p12) found little incremental value over shared selection or more readout training.

[Human oracle and transfer tests](experiments/human/README.md#p32) mostly target model fidelity. [P43](experiments/variant/README.md#p43) found no extra direction accuracy from separate group oracles. That bulk endpoint cannot rule out state effects. No label-free selector has demonstrated a biological gain at new loci.

### #5 Can SSA substantially reduce computation while preserving biological accuracy?

**So far.** [P25](experiments/ssa_aceso/README.md#p25) supports better approximation than Local + Gist at equal raw-token budget. Against fused dense, full inference sped up 1.0115× at 524 kb and [1.033× at 1 Mb](experiments/context/README.md#p26), with unchanged peak allocation at each length. Correlation differences were small on fold 3, but loss increased. [P30](experiments/ssa_aceso/README.md#p30) retained 1.144× on cached training batches after matched backward fusion. That timing excludes optimizer updates. [P41](experiments/variant/README.md#p41) similarly credits much of the variant throughput gain to shared engineering. Neither substantial end-to-end savings nor biological noninferiority has been established.

## Roadmap

- [ ] (proposed) Review the [matched efficiency comparison](experiments/ssa_aceso/README.md#p25), [context results](experiments/context/README.md) and [human screening evidence](experiments/human/README.md#p31e) for manuscript scope. Agree on meaningful margins.
- [ ] (proposed) Determine whether the [mouse replicate signal](experiments/mouse/README.md) survives removal of target-locus labels and beats a shared selector.
- [ ] (proposed) Resolve useful context with a fixed target and matched length-by-method comparison on independent loci. Assess full workload cost and biological loss together.

## Now

[GitHub summaries and run records](README.md#ssa-and-aceso-experiment-results) cover the historical review through [P46](experiments/mouse/README.md#p46). Research direction and roadmap await review. No approved execution step. The review used saved records only. No compute is authorized. Stop here.

**Candidate P47, design only.** Test whether the P46 signal can be predicted at unseen loci. Freeze a shared selector and a type–stage selector trained only on development loci. Withhold all target-locus ATAC from selection. Compare with C0, shuffled states and fused dense on the same independent loci using region-centered error, stage contrasts and full selection cost. Resolve locus overlap, replicate independence, effect threshold and budget before approval. Stop if the design cannot separate a deployable gain from label access.

## Parked

T2/T3 and E3/E4 have no completed matching record in the [baseline history](experiments/integration/README.md#e2). No pilot artifacts were identified for P31-A, P37, P38, P40, P44 or P45. These are gaps in the accessible record, with no inferred outcomes.

## Changes

2026-12-29. Restored questions #1, #2 and #5 at the researcher's request. The setup draft asked whether sparse attention could reduce long-context inference time with preserved quality versus fused dense. It scoped the work to the local SSA pilots and proposed matched latency, memory and quality by length. The revised draft separates usable context and cell conditioning from compute and includes companion controls.
