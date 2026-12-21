# B-SSA Pilot 4 comparison

Frozen ACESO was scored once per job on the same cached examples. All three frozen baselines matched. Pilot 4 uses the fixed Pilot 3 scale and a DNA-only SSA query. The readout remains cell-conditioned.

![Loss changes from frozen ACESO](pilot4-loss.png)

| Step | Model | Log Pearson | Per-cell Pearson | Specificity r | Validation loss | Training loss | Gate | Top-4 Jaccard |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | Frozen ACESO | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | — | — |
| 0 | Pilot 2 | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 0.94122 |
| 0 | Pilot 3 | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 0.361186 |
| 0 | Pilot 4 · B-SSA | 0.158759519 | 0.158479854 | 0.058980722 | 0.000350810355 | 0.000308543385 | 0.0 | 1.0 |
| 100 | Pilot 2 | 0.158784866 | 0.158500254 | 0.059052069 | 0.000350802322 | 0.000308538816 | 0.00732888 | 0.940764 |
| 100 | Pilot 3 | 0.158787370 | 0.158502698 | 0.059056610 | 0.000350802089 | 0.000308538729 | 0.0073911 | 0.364966 |
| 100 | Pilot 4 · B-SSA | 0.158784837 | 0.158500239 | 0.059052121 | 0.000350802264 | 0.000308538845 | 0.00735135 | 1.0 |
| 250 | Pilot 2 | 0.159062892 | 0.158688396 | 0.060107976 | 0.000350751216 | 0.000308505725 | 0.02220007 | 0.928021 |
| 250 | Pilot 3 | 0.159082249 | 0.158704564 | 0.060143024 | 0.000350749586 | 0.000308505201 | 0.02229358 | 0.498892 |
| 250 | Pilot 4 · B-SSA | 0.159069717 | 0.158695012 | 0.060097475 | 0.000350751012 | 0.000308506016 | 0.0221233 | 1.0 |
| 500 | Pilot 2 | 0.159128249 | 0.158676535 | 0.061026555 | 0.000350723480 | 0.000308477494 | 0.03059349 | 0.986138 |
| 500 | Pilot 3 | 0.159074768 | 0.158635989 | 0.061013043 | 0.000350725546 | 0.000308477640 | 0.03070473 | 0.668229 |
| 500 | Pilot 4 · B-SSA | 0.159100980 | 0.158656180 | 0.061017703 | 0.000350724615 | 0.000308476941 | 0.03086107 | 1.0 |
| 1000 | Pilot 2 | 0.159031466 | 0.158578053 | 0.060974125 | 0.000350721588 | 0.000308472489 | 0.03276104 | 0.992785 |
| 1000 | Pilot 3 | 0.158980995 | 0.158544779 | 0.060979702 | 0.000350724091 | 0.000308473827 | 0.03321354 | 0.686929 |
| 1000 | Pilot 4 · B-SSA | 0.159064516 | 0.158617973 | 0.060933530 | 0.000350722112 | 0.000308466668 | 0.03481821 | 1.0 |

| Model | Cached baseline evaluation (s) | Seconds per update | Seconds through step 1000 evaluation | Peak GiB |
|---|---:|---:|---:|---:|
| Pilot 2 | 5.08 | 0.19722 | 585.17 | 9.905 |
| Pilot 3 | 4.88 | 0.19448 | 584.60 | 9.905 |
| Pilot 4 · B-SSA | 5.00 | 0.19989 | 606.15 | 9.905 |

Times through the final evaluation include startup, extraction, smoke checks and cached baseline scoring. Later diagnostics and queue time are excluded. Loss curves compare the same fixed examples at every checkpoint. Lower is better.

Jobs 56574081, 56583157 and 56586935 used identical manifests, per-epoch training samples and frozen backbone digests. Pilot 4 verified its seed-zero initialization against Pilot 3. For replay, set net.dna_only to True and net.query_scale to 4.002770972681434.
