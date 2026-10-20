# Cost profile of one optimizer evaluation

Generated 2026-10-20T01:59:25Z by `runs_atm5g/costmodel/profile_eval.py`.

* model: `G2_1D.dat`, tree: `trees/released/trees__best_436.json` (the cap-5 winner)
* machine: 8 logical cores, arm64
* setup: n_splits = 3, scoring window log10(tau_Ross) in [-5.0, 3.0], 12 timed evaluations, warm process

## 1. Stage breakdown of one evaluation

One evaluation takes **0.368 s** (median 0.358 s, range 0.323--0.408 s), rms 4.0399e+07.

| stage | s / eval | share |
|---|---:|---:|
| assign sub-bins to leaves (`assign_tree`) | 0.000 | 0.0 % |
| sort weighted opacity per group | 0.000 | 0.1 % |
| split groups into opacity segments | 0.001 | 0.2 % |
| **band averaging over the ODF** (`calculate_tau_bin_opacities`) | 0.353 | 95.9 % |
| RTE stage (interp + transfer solve) | 0.010 | 2.6 % |
| of which: the transfer solve (`Solver.solve_rte`) | 0.007 | 1.8 % |
| residual, rms and call overhead | 0.004 | 1.1 % |

Cross-check with an independent `cProfile` attribution of the same calls:

| stage | cProfile s / eval | share |
|---|---:|---:|
| assign | 0.000 | 0.0 % |
| sort | 0.000 | 0.1 % |
| split | 0.001 | 0.3 % |
| band_average | 0.337 | 94.0 % |
| rte | 0.009 | 2.6 % |
| solve_rte | 0.006 | 1.8 % |

## 2. Load dependence

| concurrent processes | s / eval (median) | s / eval (mean) | throughput (eval/s) | peak RSS / process |
|---:|---:|---:|---:|---:|
| 1 | 0.352 | 0.362 | 2.84 | 3.38 GB |
| 2 | 0.398 | 0.409 | 5.03 | 2.48 GB |
| 4 | 0.433 | 0.430 | 9.23 | 2.29 GB |

* the 2-process case needed 2.9 GB of swap: 2.5 GB resident per process does not fit in the 17 GB of RAM, so this point is swap-bound.
* the 4-process case needed 3.4 GB of swap: 2.3 GB resident per process does not fit in the 17 GB of RAM, so this point is swap-bound.

Wall-clock implications of the single-process cost (0.352 s per evaluation):

| budget | evaluations | wall clock, 1 process |
|---|---:|---:|
| staged search (Sect. 2.4) | 880 | 5.2 min |
| root-complete enumeration (Sect. 4) | 20133 | 118.3 min |

## 3. Band-table memo (prototype)

Bit-identity of the memoized tables against the library: **all identical** (5 groups, 15 bands).

| sweep | positions | baseline s / eval | memo s / eval | speed-up | hit rate |
|---|---:|---:|---:|---:|---:|
| root tau cut (2 leaves invalidated) | 88 | 0.359 | 0.139 | 2.59x | 57 % |
| inner tau cut at 1.05 (2 leaves invalidated) | 31 | 0.399 | 0.085 | 4.69x | 63 % |
| lambda cut at 3.82 (4 leaves invalidated) | 60 | 0.439 | 0.147 | 2.99x | 60 % |

* root tau cut (2 leaves invalidated): cold memo (empty cache) 0.304 s; rms identical to the un-memoized pipeline: True; cache 616 MB after the sweep.
* inner tau cut at 1.05 (2 leaves invalidated): cold memo (empty cache) 0.264 s; rms identical to the un-memoized pipeline: True; cache 186 MB after the sweep.
* lambda cut at 3.82 (4 leaves invalidated): cold memo (empty cache) 0.268 s; rms identical to the un-memoized pipeline: True; cache 391 MB after the sweep.

