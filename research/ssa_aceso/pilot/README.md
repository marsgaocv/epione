# Frozen mouse ACESO pilot

The single Slurm entry point is `sbatch frozen_pilot.sbatch` from the sibling slurm directory. It uses the original mm10 BED, the published stage-A best decoder and the pinned AlphaGenome revision. See [preflight](../docs/FROZEN_SSA_PREFLIGHT.md). Run CPU checks with `python -m pytest -q test_adapter.py` in the ACESO environment.

The job keeps the 320 forward-strand windows in host memory with no shift. The original dataset samples 64 cells with replacement from a deterministic per-index RNG. The saved cell indices refer to the stable sample-sorted embedding order. Each validation window keeps its own cells. The reference per-cell metric therefore correlates columns across windows, which can represent different nuclei. The specificity metric pools 32 bins before computing across-cell correlations.

The baseline is evaluated once. Step zero checks the same predictions in the adapter path. Training and validation losses at checkpoints average the original objective over each complete subset. Streaming train events report an eight-window optimizer step. Positive gains mean lower loss or higher correlation. Jaccard is averaged over distinct cell-slot pairs at fixed query blocks and then over validation windows. Routing variation alone does not establish predictive benefit.

The job writes a Slurm log here and a run directory containing manifests, JSONL configuration and metrics, and adapter-only checkpoints. Cache data expire with the process. Shared extraction, smoke checks and evaluations count toward total GPU time. Peak memory uses PyTorch allocated bytes. The adapter phase releases the backbone after checking its parameter digest. Step time includes host transfers, accumulation and the optimizer update, excluding checkpoint evaluations.
