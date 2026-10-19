# Paper re-score with the current scorer

window log10(tau_Ross) in [-5, 3]; smooth_window 15; min_opacity_delta 1.0

## G2_1D.dat

grey single-mean baseline: rms = 7.4190e+08  (max|dQ/rho| = 2.884e+09)

| tree | rms | n_groups | n_bands | n_empty | int_Q dev |
| --- | --- | --- | --- | --- | --- |
| best_436 | 4.3152e+07 | 5 | 15 | 0 | -0.19% |
| seed5g_3 | 4.6442e+07 | 5 | 15 | 0 | -0.25% |
| seed5g_0 | 9.9294e+07 | 5 | 15 | 0 | +0.08% |
| seed5g_1 | 9.1571e+07 | 5 | 15 | 0 | +0.36% |
| seed5g_2 | 8.5905e+07 | 5 | 15 | 0 | +0.14% |
| seed5g_4 | 9.1759e+07 | 5 | 15 | 0 | +0.08% |
| cap2_best | 1.8092e+08 | 2 | 6 | 0 | -0.34% |
| cap3_best | 1.2391e+08 | 3 | 9 | 0 | -0.32% |
| cap4_best | 1.0013e+08 | 4 | 12 | 0 | +0.24% |
| cap6_best | 4.4105e+07 | 6 | 18 | 0 | -0.27% |
| k4_cap2_best | 4.9701e+08 | 2 | 6 | 0 | -0.17% |
| k4_cap3_best | 3.4499e+08 | 3 | 9 | 0 | +0.87% |
| k4_cap4_best | 2.1508e+08 | 4 | 12 | 0 | +1.18% |
| k4_cap5_best | 1.5926e+08 | 5 | 15 | 0 | -0.12% |
| k4_cap6_best | 1.6241e+08 | 6 | 18 | 0 | +0.35% |

## K4_p05.dat

grey single-mean baseline: rms = 5.8464e+08  (max|dQ/rho| = 1.438e+09)

| tree | rms | n_groups | n_bands | n_empty | int_Q dev |
| --- | --- | --- | --- | --- | --- |
| best_436 | 1.3484e+08 | 5 | 15 | 0 | -1.25% |
| seed5g_3 | 1.5823e+08 | 5 | 15 | 0 | -1.39% |
| seed5g_0 | 8.9864e+07 | 5 | 15 | 0 | -1.42% |
| seed5g_1 | 9.7741e+07 | 5 | 15 | 0 | +0.10% |
| seed5g_2 | 6.8604e+07 | 5 | 15 | 3 | -1.85% |
| seed5g_4 | 8.7976e+07 | 5 | 15 | 0 | -1.40% |
| cap2_best | 2.2944e+08 | 2 | 6 | 0 | +2.78% |
| cap3_best | 2.2788e+08 | 3 | 9 | 0 | +2.43% |
| cap4_best | 8.8330e+07 | 4 | 12 | 0 | -1.71% |
| cap6_best | 1.5800e+08 | 6 | 18 | 0 | -1.44% |
| k4_cap2_best | 1.0880e+08 | 2 | 6 | 0 | +0.65% |
| k4_cap3_best | 9.6027e+07 | 3 | 9 | 0 | -0.51% |
| k4_cap4_best | 7.8507e+07 | 4 | 12 | 0 | -1.25% |
| k4_cap5_best | 3.4647e+07 | 5 | 15 | 0 | -1.18% |
| k4_cap6_best | 2.9335e+07 | 6 | 18 | 0 | -0.85% |

Cross tests (G2 trees on K4 and vice versa) are implicit in the two tables above.
