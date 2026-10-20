# Root-complete staging (A3) -- results

Generated 2026-10-20T03:32:52 from the driver outputs in `runs_atm5g/rootcomplete/`.

Every number states its evaluation budget. The control is the campaign's own staged-path
run for the same atmosphere (seed 0), re-scored with the paper's defaults
(window [-5, 3], smooth window 15).

## Summary

| atmosphere | experiment | control (staged) rms | root-complete rms | evals (RC) | branches / canonical roots | distinct partitions |
|---|---|---|---|---|---|---|
| G2_1D.dat | grid-220-stride3 | 4.752e+07 | 6.601e+07 | 6713 | 30 / 88 | 4390 |
| G2_1D.dat | grid-220-stride6 | 4.752e+07 | 6.796e+07 | 3357 | 15 / 88 | 2251 |
| K4_p05.dat | grid-220-stride3 | 3.112e+07 | 3.104e+07 | 5366 | 24 / 72 | 2971 |
| K4_p05.dat | grid-220-stride6 | 3.112e+07 | 3.308e+07 | 2683 | 12 / 72 | 1554 |
| mean_atmosphere_group_05.dat | beam-220-stride6 | 4.899e+07 | 5.041e+07 | 3356 | 15 / 90 | 2383 |
| mean_atmosphere_group_05.dat | grid-220-full | 4.899e+07 | 2.881e+07 | 20133 | 90 / 90 | 13439 |
| mean_atmosphere_group_05.dat | grid-8-matched-budget | 4.899e+07 | 1.229e+08 | 1675 | 90 / 90 | 524 |
| mean_atmosphere_group_06.dat | grid-220-stride6 | 3.781e+07 | 3.622e+07 | 3356 | 15 / 88 | 2227 |

`rescored` is the independent re-scoring of the saved winner tree (same window and
smooth window); it must agree with the run's own rms.

| atmosphere | experiment | root-complete rms | re-scored rms |
|---|---|---|---|
| G2_1D.dat | grid-220-stride3 | 6.601e+07 | 6.601e+07 |
| G2_1D.dat | grid-220-stride6 | 6.796e+07 | 6.796e+07 |
| K4_p05.dat | grid-220-stride3 | 3.104e+07 | 3.104e+07 |
| K4_p05.dat | grid-220-stride6 | 3.308e+07 | 3.308e+07 |
| mean_atmosphere_group_05.dat | beam-220-stride6 | 5.041e+07 | 5.041e+07 |
| mean_atmosphere_group_05.dat | grid-220-full | 2.881e+07 | 2.883e+07 |
| mean_atmosphere_group_05.dat | grid-8-matched-budget | 1.229e+08 | 1.229e+08 |
| mean_atmosphere_group_06.dat | grid-220-stride6 | 3.622e+07 | 3.622e+07 |

## Per-run detail

* control for G2_1D.dat: trees/atm5g/G2_1D_s0.json -> 4.752e+07; paper_v2 winner trees/best_436.json -> 4.040e+07
### G2_1D.dat -- `grid-220-stride3` (done)

* CLI: `uv run python qrad_optimize.py --model G2_1D.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 3`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 88 found in the atmosphere, 30 in scope, 30 branches run
* evaluations: 6713 total (220 per branch x 30 branches)
* distinct partitions (exact signature, summed over shards): 4390
* branch rms: min 6.601e+07, median 9.102e+07, max 1.977e+09
* best branch: root seed 3.259639894548113, final root 3.359639894548113, rms 6.601e+07
* winner tree: `runs_atm5g/rootcomplete/G2_1D_grid220_stride3_tree.json`

  * `G2_1D_grid220_stride3.json`: branches 30/30, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 6712 of 6600 planned, partitions 4390 distinct of 6712, rms min 6.601e+07 median 8.957e+07 max 1.977e+09, best root 3.359639894548113, elapsed 2384.8 s

### G2_1D.dat -- `grid-220-stride6` (done)

* CLI: `uv run python qrad_optimize.py --model G2_1D.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 6`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 88 found in the atmosphere, 15 in scope, 15 branches run
* evaluations: 3357 total (220 per branch x 15 branches)
* distinct partitions (exact signature, summed over shards): 2251
* branch rms: min 6.796e+07, median 8.812e+07, max 1.977e+09
* best branch: root seed 3.039048428533439, final root 3.2390484285334393, rms 6.796e+07
* winner tree: `runs_atm5g/rootcomplete/G2_1D_grid220_stride6_tree.json`

  * `G2_1D_grid220_stride6.json`: branches 15/15, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 3356 of 3300 planned, partitions 2251 distinct of 3356, rms min 6.796e+07 median 8.812e+07 max 1.977e+09, best root 3.2390484285334393, elapsed 1358.9 s

* control for K4_p05.dat: trees/atm5g/K4_p05_s0.json -> 3.112e+07; paper_v2 winner trees/atm5g/K4_p05_s2.json -> 2.959e+07
### K4_p05.dat -- `grid-220-stride3` (done)

* CLI: `uv run python qrad_optimize.py --model K4_p05.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 3`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 72 found in the atmosphere, 24 in scope, 24 branches run
* evaluations: 5366 total (220 per branch x 24 branches)
* distinct partitions (exact signature, summed over shards): 2971
* branch rms: min 3.104e+07, median 6.637e+07, max 9.167e+07
* best branch: root seed 1.666740174575799, final root 1.8667401745757992, rms 3.104e+07
* winner tree: `runs_atm5g/rootcomplete/K4_p05_grid220_stride3_tree.json`

  * `K4_p05_grid220_stride3.json`: branches 24/24, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 5365 of 5280 planned, partitions 2971 distinct of 5365, rms min 3.104e+07 median 6.505e+07 max 9.167e+07, best root 1.8667401745757992, elapsed 1851.8 s

### K4_p05.dat -- `grid-220-stride6` (done)

* CLI: `uv run python qrad_optimize.py --model K4_p05.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 6`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 72 found in the atmosphere, 12 in scope, 12 branches run
* evaluations: 2683 total (220 per branch x 12 branches)
* distinct partitions (exact signature, summed over shards): 1554
* branch rms: min 3.308e+07, median 6.637e+07, max 9.020e+07
* best branch: root seed 1.42072858924945, final root 1.7207285892494502, rms 3.308e+07
* winner tree: `runs_atm5g/rootcomplete/K4_p05_grid220_stride6_tree.json`

  * `K4_p05_grid220_stride6.json`: branches 12/12, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 2682 of 2640 planned, partitions 1554 distinct of 2682, rms min 3.308e+07 median 6.276e+07 max 9.020e+07, best root 1.7207285892494502, elapsed 1162.4 s

* control for mean_atmosphere_group_05.dat: trees/atm5g/mean_atmosphere_group_05_s0.json -> 4.899e+07; paper_v2 winner trees/atm5g/mean_atmosphere_group_05_s2.json -> 2.948e+07
### mean_atmosphere_group_05.dat -- `beam-220-stride6` (done)

* CLI: `uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc beam --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 6`
* seed 0, alloc beam, 220 evaluations per branch
* canonical root positions: 90 found in the atmosphere, 15 in scope, 15 branches run
* evaluations: 3356 total (220 per branch x 15 branches)
* distinct partitions (exact signature, summed over shards): 2383
* branch rms: min 5.041e+07, median 8.316e+07, max 1.136e+08
* best branch: root seed 0.6097665642019275, final root 0.6097665642019275, rms 5.041e+07
* winner tree: `runs_atm5g/rootcomplete/g05_beam220_stride6_tree.json`

  * `g05_beam220_stride6.json`: branches 15/15, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 3355 of 3300 planned, partitions 2383 distinct of 3355, rms min 5.041e+07 median 8.316e+07 max 1.136e+08, best root 0.6097665642019275, elapsed 1384.2 s

### mean_atmosphere_group_05.dat -- `grid-220-full` (done)

* CLI: `uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 4`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 90 found in the atmosphere, 23 in scope, 90 branches run
* evaluations: 20133 total (220 per branch x 90 branches)
* distinct partitions (exact signature, summed over shards): 13439
* branch rms: min 2.881e+07, median 5.493e+07, max 1.423e+09
* best branch: root seed 3.696863333330392, final root 3.596863333330392, rms 2.881e+07
* winner tree: `runs_atm5g/rootcomplete/g05_grid220_full_s0_tree.json`

  * `g05_grid220_full_s0.json`: branches 23/23, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 5144 of 5060 planned, partitions 3459 distinct of 5144, rms min 2.883e+07 median 5.493e+07 max 1.420e+09, best root 3.556879593203544, elapsed 2595.6 s
  * `g05_grid220_full_s1.json`: branches 23/23, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 5143 of 5060 planned, partitions 3333 distinct of 5143, rms min 2.883e+07 median 6.300e+07 max 1.423e+09, best root 3.5375072442278723, elapsed 2662.0 s
  * `g05_grid220_full_s2.json`: branches 22/22, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 4920 of 4840 planned, partitions 3291 distinct of 4920, rms min 2.883e+07 median 5.607e+07 max 1.423e+09, best root 3.5175253894205767, elapsed 2871.5 s
  * `g05_grid220_full_s3.json`: branches 22/22, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 4922 of 4840 planned, partitions 3356 distinct of 4922, rms min 2.881e+07 median 5.164e+07 max 1.419e+09, best root 3.596863333330392, elapsed 2633.7 s

### mean_atmosphere_group_05.dat -- `grid-8-matched-budget` (done)

* CLI: `uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat --max-groups 5 --root-complete --root-branch-evals 8 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 800000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2`
* seed 0, alloc grid, 8 evaluations per branch
* canonical root positions: 90 found in the atmosphere, 90 in scope, 90 branches run
* evaluations: 1675 total (8 per branch x 90 branches)
* distinct partitions (exact signature, summed over shards): 524
* branch rms: min 1.229e+08, median 3.641e+08, max 2.145e+09
* best branch: root seed 1.8692335974033272, final root 1.8692335974033272, rms 1.229e+08
* winner tree: `runs_atm5g/rootcomplete/g05_grid8_matched_tree.json`

  * `g05_grid8_matched.json`: branches 90/90, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 1674 of 720 planned, partitions 524 distinct of 1674, rms min 1.229e+08 median 3.639e+08 max 2.145e+09, best root 1.8692335974033272, elapsed 876.6 s

* control for mean_atmosphere_group_06.dat: trees/atm5g/mean_atmosphere_group_06_s0.json -> 3.781e+07; paper_v2 winner trees/atm5g/mean_atmosphere_group_06_s0.json -> 3.622e+07
### mean_atmosphere_group_06.dat -- `grid-220-stride6` (done)

* CLI: `uv run python qrad_optimize.py --model mean_atmosphere_group_06.dat --max-groups 5 --root-complete --root-branch-evals 220 --root-max-branches 0 --root-alloc grid --n-splits 3 --split-mode fitted --rank-mode weighted --smooth-window 15 --seed 0 --window-lo -5.0 --window-hi 3.0 --max-evals 22000000 --max-seconds 1000000000 --root-alloc-lam-lo 3.7 --root-alloc-lam-hi 3.9 --root-alloc-dlam 0.1 --root-alloc-tau-lo 0.4 --root-alloc-tau-hi 2.2 --root-alloc-dtau 0.2 --position-stride 6`
* seed 0, alloc grid, 220 evaluations per branch
* canonical root positions: 88 found in the atmosphere, 15 in scope, 15 branches run
* evaluations: 3356 total (220 per branch x 15 branches)
* distinct partitions (exact signature, summed over shards): 2227
* branch rms: min 3.622e+07, median 7.467e+07, max 1.923e+09
* best branch: root seed 4.0759049726900205, final root 4.0759049726900205, rms 3.622e+07
* winner tree: `runs_atm5g/rootcomplete/mean_atmosphere_group_06_grid220_stride6_tree.json`

  * `mean_atmosphere_group_06_grid220_stride6.json`: branches 15/15, skipped {'infeasible': 0, 'empty_child': 0, 'max_branches': 0, 'budget': 0}, evals 3355 of 3300 planned, partitions 2227 distinct of 3355, rms min 3.622e+07 median 7.467e+07 max 1.923e+09, best root 4.0759049726900205, elapsed 1354.9 s

