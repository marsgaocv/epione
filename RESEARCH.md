# Research workflow on Sherlock

This checkout uses [marsgaocv/research at fc804bd](https://github.com/marsgaocv/research/tree/fc804bd4698844e33a3e2bea975c70a37c0f39e9) from main. The upstream MIT notice is in [tools/LICENSE.research](tools/LICENSE.research). The package README and legacy work remain in place.

## Start here

1. Review [GOAL.md](GOAL.md), especially **Now**. Confirm the objective, scope, completion criteria and first step. Record a budget and stopping rule before authorizing computation.
2. Follow the question links in [GOAL.md](GOAL.md) to the eight benchmark pages and consult [METHODS.md](METHODS.md) for design history. Open the Markdown pages to follow links to local sources outside the dashboard.
3. Continue the existing pilot numbering. Add a heading with the purpose and limit. For a claim, write the question, decision criterion, comparison, planned figure or table and run labels first. The [example](experiments/example/README.md) shows the format. Copy it only for a new setting.
4. Review and commit the intended harness and source files before a substantive run. The recorder lists untracked files but saves their contents only when explicitly supplied with `--config`. Check the working tree carefully for unrelated files, logs, data and credentials.
5. Inside an authorized Slurm job, run the wrapper from the repository root in front of the existing command. Replace the example label and command below. Keep the job's environment setup and resource requests. Use the correct Python executable for the workload.

   ```bash
   tools/sherlock run.py ssa_aceso pNN-label -- srun YOUR_COMMAND
   ```

6. Inspect `experiments/ssa_aceso/runs/<run_id>/`, including the saved plan, command, commit, console and exit status. Record the finding on the pilot page and update **Now** with actual spend. Rebuild the dashboard and open `dashboard/index.html` locally. Keep the assets directory beside the HTML files.

## Reading the history

The migration through P46 preserves pilot IDs and groups related subarms on their original page. On GitHub, start with the [experiment summaries](README.md#ssa-and-aceso-experiment-results). For the local dashboard, run `tools/sherlock dashboard.py` and open `dashboard/index.html`. Short pilot anchors such as `#p25` work in the dashboard. Expand Pilots for the chronology. “Testing” means provisional. The records contain no scheduled work.

Historical `runs/slurm-*/run.json` files come from Sherlock accounting for identifiable allocations, including failed attempts and array tasks. Times are UTC. GPU time means allocation wall time. A completed job may be analysis only. A failed job may have written valid results. The Markdown explains exceptions. Several jobs can serve one comparison. Run counts are neither independent samples nor a full project cost.

The two cancelled submissions without a start and the mixed T0 development session are documented on the integration page. Wait helpers are excluded. CPU commands from standard input 57175379, 57191217 and 57269169 could not be tied to a specific analysis. 57268299 ran in the P26 output directory and is listed without attributing a result. Archived code on the residual branch can be read via the [residual page](experiments/residual/README.md). Some sources are local, untracked or ignored and will be absent from a clean checkout. Preserve important files outside scratch.

## Check the harness

From the repository root in a Sherlock shell with modules available, run

```bash
tools/sherlock run.py --help
tools/sherlock test_dashboard.py
tools/sherlock test_run.py RunTest.test_success RunTest.test_uncommitted_changes RunTest.test_slurm
tools/sherlock dashboard.py
```

The launcher uses the ACESO Python from [paths.sh](research/ssa_aceso/env/paths.sh) and the Git 2.45.1 module for commit and patch capture. Only dashboard commands add the separate Mistune directory to the Python path. To restore that dependency on Sherlock if missing, check available modules first and then use

```bash
source research/ssa_aceso/env/paths.sh
"$ACESO_ENV/bin/python" -m pip install --only-binary=:all: --no-deps \
  --target "$GROUP_HOME/marsgao/epione-harness/mistune-3.0.2" -r tools/requirements.txt
```

On another machine, use Python 3.7+ with the pinned requirements and modern Git. Replace `tools/sherlock dashboard.py` with `python tools/dashboard.py` and likewise for the recorder.

## Update from upstream

Compare a fresh template checkout against the pinned revision above. Review changes to the skills, tools and agent rules. Preserve Epione's project facts, launcher, ignore rules and research records. The original blank GOAL and METHODS pages live in `tools/fixtures/` for the empty-project test. Refresh those fixtures if the template changes. Repeat the checks above and update the revision link.
