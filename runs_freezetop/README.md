# runs_freezetop — freeze-top and smooth-window A/B (Oct 19)

Fresh A/B runs for the two claims in the manuscript that had no traceable source:
the `--no-freeze-top` sentence (Sect. 2) and the smooth-window paragraph
(Sect. 4, "How much of the win is the opacity split?").

All runs: model G2_1D.dat, `--max-groups 5`, staged path, beam width 3,
budget 1400 evals / 3600 s, logged with the present default scorer
(window log10 tau_Ross in [-5, 3]) unless noted.

## Freeze-top A/B

| run | seed | mode | final rms (window 15) | evals | wall |
|---|---|---|---|---|---|
| `nofreeze_G2_s0.json/.log` | 0 | `--no-freeze-top` | 4.6657e7 | 1309 | 444 s |
| `nofreeze_G2_s1.json/.log` | 1 | `--no-freeze-top` | 4.9429e7 | 1333 | 442 s |
| `nofreeze_G2_s2.json/.log` | 2 | `--no-freeze-top` | 4.9429e7 | 1333 | 448 s |

Frozen counterparts (present scorer): `trees/atm5g/G2_1D_s0.json` = 4.7517e7,
`trees/atm5g/G2_1D_s1.json` = 5.0527e7 (re-scored by
`runs_atm5g/paper_rescore.py` and re-verified here).

Findings:
- No freeze-top penalty reproduces: releasing the top cut is ~2 % *better* on
  both seed paths (s0: 4.67e7 vs 4.75e7; s1: 4.94e7 vs 5.05e7), and no
  nofreeze run stalls (the old "stalls at 8.61e7 on a third seed" claim has no
  source; 8.61e7 is approximately the *staged-lambda checkpoint* of the nofreeze
  s0 run, not a final).
- Seeds 1 and 2 converge to the identical tree (same 5 leaves, 4.9429e7), so
  the three seed labels resolve to two distinct search paths.
- `trees/atm5g/G2_1D_s2.json` (5.0786e7) is a *cross-seed* run (started from
  mean_atmosphere_group_04_s0's tiling at 5.3273e7), not a plain frozen s2 run,
  so the s2 pair is not a clean A/B.
- Manuscript wording (Sect. 2): "shifts the same seed paths' finals by only
  ~2 % and finds no basin better than the campaign winner".

## Smooth-window A/B (window 7 vs 15)

| run | seed | mode | smooth | final (logged) | evals | wall |
|---|---|---|---|---|---|---|
| `window7_G2_s0.json/.log` | 0 | frozen (default) | 7 | 4.9215e7 | 1200 | 427 s |

Comparisons (all as smooth-window-15 metrics):
- window-7 tree re-scored at 15: **4.8531e7** (`score_binning(..., smooth_window=15)`);
- window-15 search on the same seed path: **4.7517e7** (`trees/atm5g/G2_1D_s0.json`).
- Explicit `smooth_window=7` re-score of the window-7 tree returns 4.9215e7,
  exactly its logged final (confirms the logged-vs-rescored gap is the scorer
  setting, not a save/state bug).
- The window-7 run stopped improving at its staged-lambda checkpoint
  (4.9215e7 at eval 778, unchanged through topo at 1199): window 7 searches
  into a worse basin.

Manuscript wording (Sect. 4): "the same seed path and budget, optimized at
window 7, ends at 4.85e7 when re-scored at 15, against 4.75e7 optimized at 15".

## Post-release update (root-release phase)

The final `root-release` phase changes both conclusions above:

- **Freeze-top A/B.** On the two clean seed paths the frozen and no-freeze runs
  converge to identical released finals (seed 0: 4.6384e7 both; seed 1:
  4.6442e7 both). The frozen s2 entry is a cross-seed run, not a clean A/B.
  The freeze is therefore a search-cost saving, not an optimality restriction.
- **Smooth window.** The window-7 tree releases to **4.5102e7** on the
  window-15 metric, better than the window-15 run's 4.6384e7. The pre-release
  ranking (4.8531 vs 4.7517) was a frozen-root artifact: the window-7 run had
  stalled at its root. The paper reports the flip and claims no search-time
  window advantage; 15 is simply the metric all values are quoted in.
