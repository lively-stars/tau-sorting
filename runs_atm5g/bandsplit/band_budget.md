# Band budget: the (groups x opacity-splits) trade at equal band cost

Objective: rms of (Q_rad^bin - Q_rad^full)/rho over log10(tau_Ross) in [-5, 3], model G2_1D.dat, smooth window 15. Lower is better.

`optimized` = full qrad_optimize.py run at that (groups, splits) pair;
`rescored` = an existing released tiling re-scored at that split count (no search).

## Re-scored released tilings (fixed tiling, varying split count)

| tiling | leaves | splits | bands | rms | mode |
| --- | --- | --- | --- | --- | --- |
| trees__best_436 | 5 | 1 | 5 | 2.9435e+08 | rescored |
| trees__best_436 | 5 | 2 | 10 | 2.7320e+08 | rescored |
| trees__best_436 | 5 | 3 | 15 | 4.0399e+07 | rescored |
| trees__best_436 | 5 | 4 | 20 | 1.2748e+08 | rescored |
| trees__best_436 | 5 | 5 | 25 | 1.3222e+08 | rescored |
| trees__best_436 | 5 | 6 | 30 | 1.3029e+08 | rescored |
| trees__seed5g_3 | 5 | 1 | 5 | 2.4194e+08 | rescored |
| trees__seed5g_3 | 5 | 2 | 10 | 1.7174e+08 | rescored |
| trees__seed5g_3 | 5 | 3 | 15 | 4.6442e+07 | rescored |
| trees__seed5g_3 | 5 | 4 | 20 | 1.0803e+08 | rescored |
| trees__seed5g_3 | 5 | 5 | 25 | 1.1402e+08 | rescored |
| trees__seed5g_3 | 5 | 6 | 30 | 1.0763e+08 | rescored |
| trees__cap6_best | 6 | 1 | 6 | 2.5790e+08 | rescored |
| trees__cap6_best | 6 | 2 | 12 | 1.8549e+08 | rescored |
| trees__cap6_best | 6 | 3 | 18 | 4.3687e+07 | rescored |
| trees__cap6_best | 6 | 4 | 24 | 9.9380e+07 | rescored |
| trees__cap6_best | 6 | 5 | 30 | 1.1750e+08 | rescored |
| trees__cap6_best | 6 | 6 | 36 | 1.1674e+08 | rescored |
| trees__cap4_best | 4 | 1 | 4 | 1.9958e+08 | rescored |
| trees__cap4_best | 4 | 2 | 8 | 1.8766e+08 | rescored |
| trees__cap4_best | 4 | 3 | 12 | 9.9805e+07 | rescored |
| trees__cap4_best | 4 | 4 | 16 | 4.2525e+08 | rescored |
| trees__cap4_best | 4 | 5 | 20 | 4.3219e+08 | rescored |
| trees__cap4_best | 4 | 6 | 24 | 4.0988e+08 | rescored |
| trees__cap3_best | 3 | 1 | 3 | 2.4441e+08 | rescored |
| trees__cap3_best | 3 | 2 | 6 | 2.3749e+08 | rescored |
| trees__cap3_best | 3 | 3 | 9 | 1.2391e+08 | rescored |
| trees__cap3_best | 3 | 4 | 12 | 4.1036e+08 | rescored |
| trees__cap3_best | 3 | 5 | 15 | 4.0272e+08 | rescored |
| trees__cap3_best | 3 | 6 | 18 | 4.1665e+08 | rescored |
| trees__cap2_best | 2 | 1 | 2 | 4.4733e+08 | rescored |
| trees__cap2_best | 2 | 2 | 4 | 4.4335e+08 | rescored |
| trees__cap2_best | 2 | 3 | 6 | 1.8092e+08 | rescored |
| trees__cap2_best | 2 | 4 | 8 | 4.3746e+08 | rescored |
| trees__cap2_best | 2 | 5 | 10 | 4.3137e+08 | rescored |
| trees__cap2_best | 2 | 6 | 12 | 4.5767e+08 | rescored |

## Equal-band-budget matrix (optimized cells, best over the seeds)

| budget (bands) | groups | splits | rms (best of the seeds) | seeds | rms per seed | mode |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 3 | 5 | 1.1239e+08 | 2 | s0: 1.124e+08, s1: 1.124e+08 | optimized |
| 15 | 5 | 3 | 4.6384e+07 | 2 | s0: 4.638e+07, s1: 4.644e+07 | optimized |
| 15 | 15 | 1 | 1.1505e+08 | 2 | s0: 1.150e+08, s1: 1.150e+08 | optimized |
| 18 | 6 | 3 | 4.3687e+07 | 2 | s0: 4.369e+07, s1: 4.454e+07 | optimized |
| 18 | 9 | 2 | 1.5977e+08 | 2 | s0: 1.598e+08, s1: 1.598e+08 | optimized |
| 18 | 18 | 1 | 1.1505e+08 | 2 | s0: 1.150e+08, s1: 1.150e+08 | optimized |
| 24 | 4 | 6 | 1.0371e+08 | 2 | s0: 1.037e+08, s1: 1.037e+08 | optimized |
| 24 | 6 | 4 | 5.8103e+07 | 2 | s0: 5.810e+07, s1: 5.810e+07 | optimized |
| 24 | 8 | 3 | 4.4660e+07 | 2 | s0: 4.525e+07, s1: 4.466e+07 | optimized |
| 24 | 12 | 2 | 1.1468e+08 | 2 | s0: 1.147e+08, s1: 1.147e+08 | optimized |
| 24 | 24 | 1 | 1.1505e+08 | 2 | s0: 1.150e+08, s1: 1.150e+08 | optimized |
| 25 | 5 | 5 | 8.6574e+07 | 2 | s0: 8.657e+07, s1: 8.657e+07 | optimized |

## Optimized cells in full (one row per seed)

| budget (bands) | groups | splits | rms | n_evals | elapsed [s] | seed | mode | tree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 3 | 5 | 1.1239e+08 | 208 | 82.5 | 0 | optimized | runs_atm5g/bandsplit/trees/budget15_g3_s5_seed0.json |
| 15 | 3 | 5 | 1.1239e+08 | 208 | 88.9 | 1 | optimized | runs_atm5g/bandsplit/trees/budget15_g3_s5_seed1.json |
| 15 | 5 | 3 | 4.6384e+07 | 856 | 326.9 | 0 | optimized | runs_atm5g/bandsplit/trees/budget15_g5_s3_seed0.json |
| 15 | 5 | 3 | 4.6442e+07 | 856 | 484.0 | 1 | optimized | runs_atm5g/bandsplit/trees/budget15_g5_s3_seed1.json |
| 15 | 15 | 1 | 1.1505e+08 | 883 | 279.5 | 0 | optimized | runs_atm5g/bandsplit/trees/budget15_g15_s1_seed0.json |
| 15 | 15 | 1 | 1.1505e+08 | 883 | 461.4 | 1 | optimized | runs_atm5g/bandsplit/trees/budget15_g15_s1_seed1.json |
| 18 | 6 | 3 | 4.3687e+07 | 883 | 536.2 | 0 | optimized | runs_atm5g/bandsplit/trees/budget18_g6_s3_seed0.json |
| 18 | 6 | 3 | 4.4539e+07 | 883 | 354.4 | 1 | optimized | runs_atm5g/bandsplit/trees/budget18_g6_s3_seed1.json |
| 18 | 9 | 2 | 1.5977e+08 | 887 | 522.0 | 0 | optimized | runs_atm5g/bandsplit/trees/budget18_g9_s2_seed0.json |
| 18 | 9 | 2 | 1.5977e+08 | 887 | 348.3 | 1 | optimized | runs_atm5g/bandsplit/trees/budget18_g9_s2_seed1.json |
| 18 | 18 | 1 | 1.1505e+08 | 883 | 346.4 | 0 | optimized | runs_atm5g/bandsplit/trees/budget18_g18_s1_seed0.json |
| 18 | 18 | 1 | 1.1505e+08 | 883 | 297.5 | 1 | optimized | runs_atm5g/bandsplit/trees/budget18_g18_s1_seed1.json |
| 24 | 4 | 6 | 1.0371e+08 | 371 | 149.5 | 0 | optimized | runs_atm5g/bandsplit/trees/budget24_g4_s6_seed0.json |
| 24 | 4 | 6 | 1.0371e+08 | 371 | 150.2 | 1 | optimized | runs_atm5g/bandsplit/trees/budget24_g4_s6_seed1.json |
| 24 | 6 | 4 | 5.8103e+07 | 883 | 371.6 | 0 | optimized | runs_atm5g/bandsplit/trees/budget24_g6_s4_seed0.json |
| 24 | 6 | 4 | 5.8103e+07 | 883 | 370.7 | 1 | optimized | runs_atm5g/bandsplit/trees/budget24_g6_s4_seed1.json |
| 24 | 8 | 3 | 4.5249e+07 | 862 | 365.2 | 0 | optimized | runs_atm5g/bandsplit/trees/budget24_g8_s3_seed0.json |
| 24 | 8 | 3 | 4.4660e+07 | 883 | 332.5 | 1 | optimized | runs_atm5g/bandsplit/trees/budget24_g8_s3_seed1.json |
| 24 | 12 | 2 | 1.1468e+08 | 872 | 368.3 | 0 | optimized | runs_atm5g/bandsplit/trees/budget24_g12_s2_seed0.json |
| 24 | 12 | 2 | 1.1468e+08 | 872 | 321.9 | 1 | optimized | runs_atm5g/bandsplit/trees/budget24_g12_s2_seed1.json |
| 24 | 24 | 1 | 1.1505e+08 | 883 | 356.0 | 0 | optimized | runs_atm5g/bandsplit/trees/budget24_g24_s1_seed0.json |
| 24 | 24 | 1 | 1.1505e+08 | 883 | 300.9 | 1 | optimized | runs_atm5g/bandsplit/trees/budget24_g24_s1_seed1.json |
| 25 | 5 | 5 | 8.6574e+07 | 856 | 388.2 | 0 | optimized | runs_atm5g/bandsplit/trees/budget25_g5_s5_seed0.json |
| 25 | 5 | 5 | 8.6574e+07 | 856 | 375.6 | 1 | optimized | runs_atm5g/bandsplit/trees/budget25_g5_s5_seed1.json |

