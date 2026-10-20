# Split ablation: the rule that places the opacity-segment boundaries

Rms of the Q_rad residual over log10(tau_Ross) in [-5, 3]; lower is better.
Fixed tiling (the released trees), only the split rule changes.

## trees__best_436

| rule | smooth window | bands | rms |
| --- | --- | --- | --- |
| fitted N=2 | 15 | 10 | 2.7320e+08 |
| fitted N=3 (control) | 15 | 15 | 4.0399e+07 |
| fitted N=4 | 15 | 20 | 1.2748e+08 |
| fitted N=5 | 15 | 25 | 1.3222e+08 |
| equal-count N=2 | 15 | 10 | 3.3102e+08 |
| equal-count N=3 | 15 | 15 | 3.2277e+08 |
| equal-count N=4 | 15 | 20 | 3.3817e+08 |
| equal-log-width N=2 | 15 | 10 | 2.0784e+08 |
| equal-log-width N=3 | 15 | 15 | 2.3902e+08 |
| equal-log-width N=4 | 15 | 20 | 1.3807e+08 |
| fitted N=3, raw-kappa rank | 15 | 15 | 5.5689e+07 |
| fitted N=4, raw-kappa rank | 15 | 20 | 1.1663e+08 |
| fitted N=2 | 7 | 10 | 2.6306e+08 |
| fitted N=3 (control) | 7 | 15 | 4.1162e+07 |
| fitted N=4 | 7 | 20 | 1.3637e+08 |
| fitted N=5 | 7 | 25 | 1.4228e+08 |
| equal-count N=2 | 7 | 10 | 3.3102e+08 |
| equal-count N=3 | 7 | 15 | 3.2277e+08 |
| equal-count N=4 | 7 | 20 | 3.3817e+08 |
| equal-log-width N=2 | 7 | 10 | 1.9255e+08 |
| equal-log-width N=3 | 7 | 15 | 2.8968e+08 |
| equal-log-width N=4 | 7 | 20 | 1.1840e+08 |
| fitted N=3, raw-kappa rank | 7 | 15 | 5.7156e+07 |
| fitted N=4, raw-kappa rank | 7 | 20 | 1.1515e+08 |

* trees__best_436, smooth window 15: control (fitted, 3 segments) 4.0399e+07, raw-kappa rank 5.5689e+07; the fixed-fraction alternatives span 1.2748e+08 to 3.3817e+08 (a factor 3.2 to 8.4 above the control).
* trees__best_436, smooth window 7: control (fitted, 3 segments) 4.1162e+07, raw-kappa rank 5.7156e+07; the fixed-fraction alternatives span 1.1840e+08 to 3.3817e+08 (a factor 2.9 to 8.2 above the control).

## trees__seed5g_3

| rule | smooth window | bands | rms |
| --- | --- | --- | --- |
| fitted N=2 | 15 | 10 | 1.7174e+08 |
| fitted N=3 (control) | 15 | 15 | 4.6442e+07 |
| fitted N=4 | 15 | 20 | 1.0803e+08 |
| fitted N=5 | 15 | 25 | 1.1402e+08 |
| equal-count N=2 | 15 | 10 | 2.0825e+08 |
| equal-count N=3 | 15 | 15 | 2.2459e+08 |
| equal-count N=4 | 15 | 20 | 2.3343e+08 |
| equal-log-width N=2 | 15 | 10 | 2.4437e+08 |
| equal-log-width N=3 | 15 | 15 | 1.1389e+08 |
| equal-log-width N=4 | 15 | 20 | 1.0724e+08 |
| fitted N=3, raw-kappa rank | 15 | 15 | 8.3320e+07 |
| fitted N=4, raw-kappa rank | 15 | 20 | 8.0828e+07 |
| fitted N=2 | 7 | 10 | 1.7192e+08 |
| fitted N=3 (control) | 7 | 15 | 4.8733e+07 |
| fitted N=4 | 7 | 20 | 1.1798e+08 |
| fitted N=5 | 7 | 25 | 1.2002e+08 |
| equal-count N=2 | 7 | 10 | 2.0825e+08 |
| equal-count N=3 | 7 | 15 | 2.2459e+08 |
| equal-count N=4 | 7 | 20 | 2.3343e+08 |
| equal-log-width N=2 | 7 | 10 | 2.2228e+08 |
| equal-log-width N=3 | 7 | 15 | 1.7232e+08 |
| equal-log-width N=4 | 7 | 20 | 1.3010e+08 |
| fitted N=3, raw-kappa rank | 7 | 15 | 8.8895e+07 |
| fitted N=4, raw-kappa rank | 7 | 20 | 7.8474e+07 |

* trees__seed5g_3, smooth window 15: control (fitted, 3 segments) 4.6442e+07, raw-kappa rank 8.3320e+07; the fixed-fraction alternatives span 1.0724e+08 to 2.4437e+08 (a factor 2.3 to 5.3 above the control).
* trees__seed5g_3, smooth window 7: control (fitted, 3 segments) 4.8733e+07, raw-kappa rank 8.8895e+07; the fixed-fraction alternatives span 1.1798e+08 to 2.3343e+08 (a factor 2.4 to 4.8 above the control).

