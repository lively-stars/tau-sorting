# Optimal binning trees

Guillotine-tree tilings (`{"window_tau", "window_lam", "root"}` JSON, loadable
via `qrad_optimize.load_tree` / `--load-tree`) behind the paper's claimed optima.

Two generations live here:

- the top-level files are the **campaign archive**: trees as they came out of
  the staged search (frozen staged root), at the scored values logged during the
  campaign;
- `released/` holds the **paper finals**: the same trees after the final
  `root-release` phase (or its exact replay, `runs_atm5g/root_release_apply.py`),
  re-scored at the present default `smooth_window=15`;
- `atm5g/` is the raw 12-atmosphere campaign archive (frozen staged root),
  mirrored post-release as `released/trees__atm5g__*`.

Use `released/` to reproduce the paper's numbers; the top-level trees document
how the search arrived there. Names match (`trees/best_436.json` ->
`trees/released/best_436.json`).

Setup throughout: staged path, `models/G2_1D.dat` (K4 rows use `K4_p05.dat`),
window log10(tau_Ross) in `[-5, 3]`, smooth_window 15.

## Released finals used in the paper

| file | rms | provenance |
| --- | --- | --- |
| `released/best_436.json` | **4.04e7** | verification seed 1, cap 5 (G2 best) |
| `released/seed5g_3.json` | 4.64e7 | Oct-8 campaign seed 3, cap 5 (REALLOC cliff evals 570->676) |
| `released/cap2_best.json` | 1.81e8 | seed 0, `--max-groups 2 --initial-tau-bins 2` |
| `released/cap3_best.json` | 1.24e8 | freeze study, seed 0, cap 3 |
| `released/cap4_best.json` | 9.98e7 | freeze study, seed 1, cap 4 |
| `released/cap6_best.json` | 4.37e7 | freeze study, seed 0, cap 6 |
| `released/k4_cap2_best.json` | 1.09e8 (K4) | K4 ladder, seed 0, cap 2 |
| `released/k4_cap3_best.json` | 9.60e7 (K4) | K4 ladder, seed 1, cap 3 |
| `released/k4_cap4_best.json` | 7.85e7 (K4) | K4 ladder, seed 0, cap 4 |
| `released/k4_cap5_best.json` | **2.96e7** (K4 best at cap 5) | K4 ladder, seed 0, cap 5 |
| `released/k4_cap6_best.json` | **2.89e7** (K4 best overall) | K4 ladder, seed 0, cap 6 |

`released/` also carries the 12-atmosphere campaign trees (`trees__atm5g__*`,
including the cross-seeded `*_s2` winners of Sect. 6), the freeze-top A/B
(`nofreeze_*`) and the window-7 run (`runs_freezetop__window7_G2_s0.json`).
The full score tables are in `runs_atm5g/paper_v2.json`.

Re-score any tree with:
```bash
uv run python -c "import json, qrad_core; print(qrad_core.score_binning(None,None,None,'G2_1D.dat',binning_tree=json.load(open('trees/released/best_436.json')))['rms'])"
```
