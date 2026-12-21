# Pilot 2 routing diagnostic

Job 56579935 evaluated checkpoints from 56574081 on the original 64 validation windows and their 64 fixed cell slots. All four unpermuted metrics reproduced exactly at each checkpoint. No fitting or test evaluation. The [numeric results](diagnostic-56579935.json) include original and shuffled scores and replay differences.

Mean L2 norms were 52.9961 per DNA token, 52.6879 for the DNA block mean and 1.0000 per RNA state throughout. Projected queries below precede the shared 0.25 attention scaling. Ratios divide mean norms. Cosines average distinct cell-slot pairs at fixed blocks.

| Step | DNA query | Cell query | DNA/cell | Combined cosine | Cell cosine |
|---:|---:|---:|---:|---:|---:|
| 0 | 5.6795 | 0.20264 | 28.03 | 0.999220 | 0.421792 |
| 250 | 5.6835 | 0.20259 | 28.05 | 0.999220 | 0.421796 |
| 500 | 5.9683 | 0.20254 | 29.47 | 0.999292 | 0.421835 |
| 1000 | 7.1248 | 0.20242 | 35.20 | 0.999506 | 0.421669 |

Routing logits use the original four-head average. The first two SDs run over 96 candidates. Cross-cell SD is per candidate, shown raw and after subtracting each cell’s mean across candidates. The latter removes offsets irrelevant to rank. Pair SD measures the score difference across cells for the reference cell’s fourth and fifth candidates. Reversal counts how often another cell ranks that fifth candidate strictly above the fourth. All SDs are population SDs averaged after computation.

| Step | DNA SD | Cell SD | Cross-cell SD | Centered SD | Pair SD | Mean 4–5 gap | Reversal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .022589 | .001271 | .006120 | .000782 | .000854 | .002806 | 10.57% |
| 250 | .027627 | .001283 | .006144 | .000783 | .001463 | .004872 | 13.54% |
| 500 | .086514 | .001335 | .006555 | .000795 | .001202 | .038909 | 3.11% |
| 1000 | .214326 | .001532 | .008214 | .000886 | .001170 | .103258 | 1.71% |

Top-four Jaccard against original compares the same cell and block. Cross-cell values compare different cell slots at a fixed block. Original against itself is 1 throughout.

| Step | DNA vs original | Cell vs original | Original cross-cell | DNA cross-cell | Cell cross-cell |
|---:|---:|---:|---:|---:|---:|
| 0 | .9477 | .0871 | .9412 | 1 | .2995 |
| 250 | .9284 | .2299 | .9280 | 1 | .3042 |
| 500 | .9881 | .3834 | .9861 | 1 | .3215 |
| 1000 | .9927 | .4176 | .9928 | 1 | .3428 |

One within-window permutation from NumPy default_rng((0, manifest_index)) was reused across checkpoints. Only the adapter received shuffled states. Changes below equal shuffled minus original with fixed readout, labels and loss.

| Step | Log Pearson | Per-cell Pearson | Specificity r | Validation loss |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 250 | +3.010e-6 | +2.161e-6 | +8.613e-6 | −3.492e-10 |
| 500 | +1.475e-6 | +1.475e-6 | −1.028e-6 | −5.821e-11 |
| 1000 | −1.207e-6 | −1.252e-6 | −2.235e-8 | +2.910e-11 |

The results support a large shared DNA contribution at initialization and increasing separation of candidate scores later. The step-250 dip shows why the mean gap alone is insufficient. This single shuffle tests sensitivity to correct cell assignment inside SSA. It cannot identify the source of the pilot’s gains or exclude cell effects on attention weights.
