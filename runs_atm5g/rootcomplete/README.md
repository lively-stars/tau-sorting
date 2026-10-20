# A3 — root-complete staging (results and tooling)

The staged optimizer freezes its root `tau` cut, so a basin that needs a different root is
unreachable from the staged seed. The **root-complete** phase removes that blind spot: every
*canonical* root `tau` cut of the atmosphere (the gap midpoints of the union of the in-window
sub-bin `tau` coordinates and the Rosseland-level thresholds — the score is piecewise constant
in the cut position) becomes a branch seed, and inside each branch an allocation-capable search
runs with the root never frozen.

## Files

| file | what it is |
|---|---|
| `run_root_complete.py` | the driver: one atmosphere per process, `--branch-evals`, `--max-branches`, `--position-stride/--position-offset` (sharding), `--alloc grid|beam`; writes one JSON per run **incrementally** (after every branch) so a partial run survives an interruption |
| `collect_root_complete.py` | builds `root_complete.json` (machine-readable: per model, per run, per branch — the canonical root position, the branch rms, the winner tree, the coverage report, the eval budget, the exact CLI invocation, the seed, the elapsed wall time) and `root_complete.md` (the same in tables); also re-scores the staged controls and the saved winner trees as an independent check |
| `probe_branch_grid.py` | the measurement behind the branch budget: which allocation-grid resolution finds the g05 basin, and at what cost |
| `root_complete.json` / `root_complete.md` | the artifacts (regenerate with the collector) |
| `*_grid220_full_s*.json` | the g05 full-scope run, one file per shard (4 shards = the 90 canonical root positions) |
| `*_grid220_stride*.json` | the g06 / G2 / K4 runs (a sixth or a third of their canonical root positions) |
| `g05_grid8_matched.json` | the matched-budget control: the staged run's own evaluation budget spread over the canonical root positions |
| `g05_beam220_stride6.json` | the ablation: the generic move set (beam grow) instead of the staged allocation grid |
| `*_tree.json` | the winning binning tree of each run (loadable with `qrad_optimize.load_tree`) |
| `partial/` | the abandoned runs of the 150-evaluation branch budget (kept as the budget-sensitivity record) |

## Reproduce

```bash
# the acid test: every canonical root position of g05, 220 evaluations per branch
uv run python runs_atm5g/rootcomplete/run_root_complete.py \
    --model mean_atmosphere_group_05.dat --branch-evals 220 --seed 0 \
    --alloc-lam-lo 3.7 --alloc-lam-hi 3.9
# (the run above was sharded over four processes with
#  --position-stride 4 --position-offset <0..3>; the shards are one experiment)

# the matched-budget control and the generic-move-set arm
uv run python runs_atm5g/rootcomplete/run_root_complete.py \
    --model mean_atmosphere_group_05.dat --branch-evals 8 --seed 0
uv run python runs_atm5g/rootcomplete/run_root_complete.py \
    --model mean_atmosphere_group_05.dat --branch-evals 220 --seed 0 --alloc beam

# the artifacts
uv run python runs_atm5g/rootcomplete/collect_root_complete.py
```

The equivalent CLI (what the optimizer itself takes) is recorded in every run JSON under
`"cli"`.
