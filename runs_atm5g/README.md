# runs_atm5g — 12-atmosphere campaign + root-release rebuild (Oct 19)

Provenance for the paper's final numbers, after the pipeline gained the
`root-release` phase (`qrad_optimize.release_root_cut` / `_release_root_scan`).

## Authority

`paper_v2.json` is the single source of truth for the values quoted in
`overleaf-paper/main.tex`:

- `scores[tree][model]` — released-tree rms on every scored atmosphere;
- `winners` — per-atmosphere seed winners (native / foreign / cross-seeded);
- `matrix` — the 12x12 cross-atmosphere matrix after refinement;
- `nofreeze` — the freeze-top A/B (`--no-freeze-top`).

`build_paper_v2.py` rebuilds it from `released_trees/`; `paper_v2.md` is a
human-readable dump. `paper_rescore.json` / `paper_rescore_curves.npz` are the
pre-release scoring artifacts kept for comparison only.

## Rebuild chain

1. `root_release_apply.py` — replays the in-line release phase exactly on an
   archived tree (feasibility-guarded scan + refine + block polish, 80-eval
   allowance); writes `released_trees/`.
2. `build_paper_v2.py` — rescores released trees at the default
   `smooth_window=15`, picks winners, assembles the 12x12 matrix.
3. Figure generators: `make_ladder_figs.py` (figs 7, 8), `make_fig2_rescored.py`
   (fig 2), `make_fig3_seed_vs_winner.py` (fig 3), `make_fig9_cross_scores.py`
   (fig 9), `matrix/make_fig10.py` (fig 10, reads
   `matrix/matrix_rms_v2.json`, derived from `paper_v2.json`).

Re-scoring a released tree:

```bash
uv run python -c "import json, qrad_core; \
print(qrad_core.score_binning(None, None, None, 'G2_1D.dat', \
binning_tree=json.load(open('trees/released/best_436.json')))['rms'])"
```

`released_trees/` is mirrored into `trees/released/` (the paper-facing copy).
The per-run campaign checkpoints and logs in this directory are gitignored.
