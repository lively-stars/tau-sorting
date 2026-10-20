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
how the search arrived there. The released copies carry a `trees__` prefix:
`trees/best_436.json` -> `trees/released/trees__best_436.json`.

Setup throughout: staged path, `models/G2_1D.dat` (K4 rows use `K4_p05.dat`),
window log10(tau_Ross) in `[-5, 3]`, smooth_window 15.

## Released finals used in the paper

| file | rms | provenance |
| --- | --- | --- |
| `released/trees__best_436.json` | **4.04e7** | verification seed 1, cap 5 (G2 best) |
| `released/trees__seed5g_3.json` | 4.64e7 | Oct-8 campaign seed 3, cap 5 (REALLOC cliff evals 570->676) |
| `released/trees__cap2_best.json` | 1.81e8 | seed 0, `--max-groups 2 --initial-tau-bins 2` |
| `released/trees__cap3_best.json` | 1.24e8 | freeze study, seed 0, cap 3 |
| `released/trees__cap4_best.json` | 9.98e7 | freeze study, seed 1, cap 4 |
| `released/trees__cap6_best.json` | 4.37e7 | freeze study, seed 0, cap 6 |
| `released/trees__k4_cap2_best.json` | 1.09e8 (K4) | K4 ladder, seed 0, cap 2 |
| `released/trees__k4_cap3_best.json` | 9.60e7 (K4) | K4 ladder, seed 1, cap 3 |
| `released/trees__k4_cap4_best.json` | 7.85e7 (K4) | K4 ladder, seed 0, cap 4 |
| `released/trees__k4_cap5_best.json` | **2.96e7** (K4 best at cap 5) | K4 ladder, seed 0, cap 5 |
| `released/trees__k4_cap6_best.json` | **2.89e7** (K4 best overall) | K4 ladder, seed 0, cap 6 |

`released/` also carries the 12-atmosphere campaign trees (`trees__atm5g__*`,
including the cross-seeded `*_s2` winners of Sect. 6), the freeze-top A/B
(`nofreeze_*`) and the window-7 run (`runs_freezetop__window7_G2_s0.json`).
The full score tables are in `runs_atm5g/paper_v2.json`.

Re-score any tree with:
```bash
uv run python -c "import json, qrad_core; print(qrad_core.score_binning(None,None,None,'G2_1D.dat',binning_tree=json.load(open('trees/released/trees__best_436.json')))['rms'])"
```

## Provenance of the archived opacity tables

The `kappa_*band_*.dat` tables in the repo root were written with
**`smooth_window=7`**, which was the default when they were produced, not the
present default of 15. They reproduce to ~1e-6 only at window 7; at window 15
the same binning differs by up to 2.2 in `ln(kappa)`. Score at 7 when comparing
against an archived table, or re-generate the table at 15.

The leaf-cap-8 control of the paper (9.65e7) was never archived as a tree, only
as an opacity table, and it is one of four archived cap-8 tables (6.87e7,
9.65e7, 1.22e8, 2.41e8 — `kappa_24band_tree8_sp3_{d4b55b4c,9eaf9333,6ab429b0,69a16ead}.dat`),
so it was one draw rather than a ceiling. Two replacement eight-leaf trees are
archived: `runs_atm5g/bandsplit/trees/budget24_g8_s3_seed{0,1}.json`
(4.47e7, re-optimized at 24 bands with the present defaults).
