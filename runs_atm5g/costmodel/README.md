# Cost model of one optimizer evaluation

Artifacts for the A5 correction of the paper's cost model: an evaluation is **not**
a transfer solve. The band averaging over the ODF sub-bins is ~96% of it; the
transfer solve is ~2%.

| file | what it is |
|---|---|
| `profile_eval.py` | the measurement: stage breakdown, load dependence, band-table memo sweeps. Writes `cost_profile.json` / `cost_profile.md`. |
| `band_table_memo.py` | the band-table memo prototype (per-band opacity table cached by its member set). Not part of the production code. |
| `memo_branch.py` | the memo measured inside a real root-complete branch (220 evaluations), against the same branch without the memo. Writes `memo_branch.json`. |
| `make_fig11.py` | renders `overleaf-paper/figures/fig11_cost_profile.pdf` from `cost_profile.json`. |
| `cost_profile.json` / `.md` | the measurements (2026-10-20). |
| `memo_branch.json` | the branch measurement. |

Reproduce:

```bash
uv run python runs_atm5g/costmodel/profile_eval.py            # ~8 min (the 4-process case is swap-bound)
uv run python runs_atm5g/costmodel/memo_branch.py --branch-evals 220
uv run python runs_atm5g/costmodel/make_fig11.py
```

## 1. Stage breakdown (G2_1D.dat, the cap-5 winner, 5 leaves / 15 bands, warm process)

One evaluation: **0.37 s** (mean of 12; median 0.36 s).

| stage | s / eval | share |
|---|---:|---:|
| assign sub-bins to leaves | 0.0001 | 0.0 % |
| sort weighted opacity per group | 0.0004 | 0.1 % |
| split into opacity segments | 0.0009 | 0.2 % |
| **band averaging over the ODF sub-bins** | **0.3532** | **95.9 %** |
| RTE stage (interpolation + transfer solve) | 0.0096 | 2.6 % |
| of which the transfer solve | 0.0066 | 1.8 % |
| residual, rms, overhead | 0.0039 | 1.1 % |

Method: the six functions the pipeline calls (`tausort.assign_tree`,
`sort_weighted_opacity_per_tau_bin`, `build_split_band_index`,
`calculate_tau_bin_opacities`, `qrad_core._qrad_from_table`,
`rte.Solver.solve_rte`) are wrapped with monotonic-clock timers inside the real
`score_binning` call (wrapper overhead ~1 us against ~0.37 s per evaluation).
Cross-checked against a `cProfile` attribution of the same calls, which agrees:
band averaging 94.0 %, RTE 2.6 %, transfer solve 1.8 %.

## 2. Load dependence

| concurrent processes | s / eval (median) | factor | throughput | peak RSS / process |
|---:|---:|---:|---:|---:|
| 1 | 0.352 | 1.00 | 2.8 eval/s | 3.4 GB |
| 2 | 0.398 | 1.13 | 5.0 eval/s | 2.5 GB |
| 4 | 0.433 | 1.23 | 9.2 eval/s | 2.3 GB |

The 2- and 4-process cases are swap-bound on this 17 GB machine (2.9 and 3.4 GB
of swap during the run), so the degradation measured here is a lower bound for a
machine with more memory. The machine is an Apple M1 Pro, 8 cores.

Wall clock at the single-process cost: 880 evaluations (the staged search of
Sect. 2.4) is 5.2 min; 20133 evaluations (the root-complete enumeration) is
about 2 h.

## 3. Band-table memo (prototype)

A band's `[nT, nP]` opacity table is a function of that band's member set alone,
so a memo keyed by the member set lets a single-cut move reuse the bands it does
not touch. The prototype reproduces the library's tables **bit for bit**
(`np.array_equal` on `kappa_planck`, `kappa_rosseland`, `kappa_mixed`, `B_band`,
`dBdT_band`, `members_per_band`).

| workload | positions / evaluations | without memo | with memo | factor | hit rate |
|---|---:|---:|---:|---:|---:|
| sweep of the root tau cut (canonical positions) | 88 | 0.359 s | 0.139 s | **2.59x** | 57 % |
| sweep of an inner tau cut (at 1.05) | 31 | 0.399 s | 0.085 s | **4.69x** | 63 % |
| sweep of the lambda cut (at 3.82) | 60 | 0.439 s | 0.147 s | **2.99x** | 60 % |
| **a full root-complete branch** | 224 evaluations | 74.5 s | 6.4 s | **11.7x** | 91 % |

The branch measurement (`memo_branch.py`) is the one that matters for the search:
both runs explore the same branch from the same seed and produce the **identical
rms on all 224 evaluations**, the identical checkpoint history and the identical
tree. The gain is much larger than on a bare cut sweep because a branch is
dominated by repeated small perturbations of one tree (the allocation grid and the
position polish), so almost every band is a cache hit. The cost is memory: the
prototype keeps every table it has seen (280 MB after a 220-evaluation branch,
0.6 GB after an 88-position sweep), so a production version would need to bound
the cache.

The prototype is deliberately *not* wired into `qrad_core.score_binning`: the
production path is untouched, so the `n_splits = 3` results are bit-identical
(`runs_atm5g/bandsplit/verify_split_identity.py`: 160/160).
