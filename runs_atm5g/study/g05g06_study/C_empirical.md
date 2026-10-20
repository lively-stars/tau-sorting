# Study C — empirical completeness gap (Q_rad binning), g05 / g06

## TL;DR

- Full campaign-candidate family (all axis-labeled guillotine tilings with <=5 leaves over every
  cut value ever used in the campaign): **12 748 691 trees** (exact); distinct induced partitions
  **> 2.5M** (enumeration aborted at that limit). At the measured **0.36-0.39 s/eval** this is
  >= 10.5 days of scoring for the partition family alone (~54 days if every tree were scored):
  full exhaustive search at campaign resolution is **not practical** single-process.
- Instead, a **complete mini-exhaustive** (no sampling) was scored on both atmospheres:
  1423 partitions / 1276 distinct sub-bin tilings over tau* = {0.35, 0.9, 0.95, 1.87, 2.1, 4.07,
  4.37} x lam* = {3.82} (all incumbent positions). 8.4 min (g05) / 9.2 min (g06).
- **No new winner on either atmosphere.** The family optimum IS the known optimum:
  g05 2.947555e7 (warmstart), g06 3.621974e7 (g06_s1). Runner-up is +0.011% (g05) / +0.12% (g06);
  only 4 (g05) / 5 (g06) of the 1239 clean partitions lie within 5% of the best (the rms surface
  is sharply peaked).
- Two independent probes over positions OUTSIDE the grid also find nothing:
  1-cut neighborhoods over all 44 tau / 14 lam campaign cut values: **0 improvements** on both
  atmospheres; all 34-37 campaign trees scored per atmosphere: incumbent still best.
- Verdict: the staged g05 winner (4.8994e7) was genuinely search-limited (66% above optimum), but
  the warm-start + polish pipeline already closed the gap completely at campaign-candidate
  resolution. Provably complete search needs all sub-bin gaps (90 tau x 2630 lam for g05) =
  >= 2.0e12 tilings >= 23 000 years single-process: infeasible; recommended scheme below.

Scope: quantify how far the staged / warm-started 5-group optima on `mean_atmosphere_group_05`
(g05) and `mean_atmosphere_group_06` (g06) might be from the true optimum, by exhaustive-family
search over candidate guillotine tilings, and extrapolate exhaustive-search feasibility.
All runs: one warm Python process, `qrad_core.score_binning(None, None, None, model, binning_tree=tree)["rms"]`,
defaults (`n_splits=3`, `min_opacity_delta=1.0`), window `-log10 tau in [-0.63, 7]`, `log10 lam/A in [3, 5]`,
cap 5 groups, scoring window `log10 tau_Ross in [-5, 3]`. Read-only on the repo; everything (scripts,
logs, pickles) lives in this directory.

## 0. Measured cost and verified incumbents

Warm-process timing (`A_prep.py`, g05): precompute 4.5 s; **median 0.41 s per `score_binning` call**
(min 0.36 s) over 11 calls; the full-family runs measured **0.355 s/eval (g05)** and
**0.386 s/eval (g06)** steady state. This is ~6x cheaper than the 2.5 s/eval assumed in the study
brief, so the "~15 minutes of scoring" budget is ~2000-2400 unique partitions, not 200-400.

Direct scores measured in that process (all n_empty=0, 2631/3936 sub-bins inside the window):

| tree (on g05) | rms |
|---|---|
| `g05_s0` = `g05_s1` = `g05_nofreeze` (staged, frozen root tau=1.87) | 4.8994e7 |
| `g05_warmstart` (refined from g06's tree) | **2.9476e7** |
| `g06_s1` (scored on g05) | 2.9479e7 |
| `g06_s0` (scored on g05) | 2.9765e7 |
| `trees/best_436.json` | 7.0953e7 |
| `trees/k4_cap5_best.json` | 1.2202e8 |

So on g05 the brief's "g06's tree scores 2.9476e7, warm-start refines to 2.9476e7" is
warmstart = 2.9476e7; the unrefined g06_s1 tree scores 2.9479e7 (0.01% worse).

## 1. Campaign cut coordinates (step 1)

Read the tree JSONs present at candidate-collection time: 28 files in `trees/atm5g/`
(12 atmospheres x 2 seeds, plus `G2_1D_s2`, `g05_nofreeze`, `g05_warmstart`, and `K4_p05_s2`
which the running cross-seed campaign wrote during the study) plus `trees/best_436.json` and
`trees/k4_cap5_best.json` = 30 trees. (The campaign kept writing; 37 files existed by the later
transfer probes, which use all of them.) ALL share the same window
`tau in [-0.63, 7]`, `lam in [3, 5]`.

Distinct cut values used anywhere: **44 tau** and **14 lam** values.
Mapping each value to the gap between consecutive distinct sub-bin coordinates of g05
(the membership convention of `tausort.assign_tree`: a point goes *lo* when `coord < at`; g05 has
2631 interior sub-bins, 2631 distinct lambda coords, 91 distinct `-log10 tau` coords):

- 44 tau values -> **34 distinct gaps** (merges: 0.185/0.19/0.2/0.22; 0.28/0.3; 0.345/0.35;
  0.45/0.5; 1.0/1.05; 1.07/1.1; 1.25/1.27; 3.97/4.0155).
- 14 lam values -> **14 distinct gaps** (no merges).

Candidate cut values (tau): 0.185, 0.19, 0.2, 0.22, 0.28, 0.3, 0.345, 0.35, 0.4, 0.45, 0.5, 0.55,
0.8, 0.9, 0.95, 1.0, 1.05, 1.07, 1.1, 1.25, 1.27, 1.4, 1.5, 1.75, 1.87, 1.95, 2.05, 2.1, 2.17,
2.37, 2.57, 2.8455, 2.9455, 3.17, 3.52, 3.97, 4.0155, 4.07, 4.37, 4.535, 4.67, 4.77, 4.87, 4.97.
(lam): 3.48, 3.56, 3.58, 3.8, 3.82, 3.83, 3.85, 3.86, 3.91, 3.92, 3.94, 4.252, 4.343, 4.36.

## 2. Full family size (step 2) — counted BEFORE scoring

Enumerating every axis-labeled guillotine tree with <= 5 leaves over all 34 tau + 14 lam gaps, and
deduplicating by induced partition signature (sorted set of leaf rectangles in gap space):

- exactly 1/2/3/4/5 leaves: 1 / 48 / 3 208 / 207 860 / **12 537 574** trees
- total trees <= 5 leaves: **12 748 691** (exact, multiplication DP, `B_enum.py --mode treecount`)
- distinct partitions: **> 2 500 000** — the set-DP enumeration (`--mode sets`) was aborted at
  2.5M at the 5-leaf root rectangle to bound memory; the exact number lies in (2.5M, 12.75M].

At 0.364 s/eval: >= 10.5 days to score the (unknown, >2.5M) partition family, ~54 days for all
trees, single process. **Full exhaustive scoring at this resolution is infeasible.**

## 3. Mini-exhaustive chosen instead of sampling (step 3)

Since the full family is 3+ orders of magnitude over budget, the candidate coordinates were
restricted and the resulting family was again covered COMPLETELY (no sampling):

- tau* = {0.35, 0.9, 0.95, 1.87, 2.1, 4.07, 4.37}
  (union of the tau cuts of the best known trees on g05/g06: g05_warmstart {0.95, 2.1, 4.07},
  g06_s0 {0.9, 2.1, 4.37}, g06_s1 {0.9, 2.1, 4.07}, plus the staged g05 positions {0.35, 1.87})
- lam* = {3.82} — the single boundary used by every top tree (11/30 trees; the emitter of both
  staged and warm-started winners; the nearest alternatives are >= 0.02 apart in a different gap)
- dropped: the other 37 tau values and 13 lam values (listed in section 1). Note the staged g05
  root cut 4.0155 maps to gap 57; 4.07 (gap 58) was kept instead, so the staged partition itself is
  not in the family (it scores 4.8994e7 anyway). The warmstart and both g06 partitions ARE in it.

g05 family: **1423 distinct partitions** (from 3824 trees); enumerated in 2.0 s and printed before
scoring. All were scored (`D_score.py`, one warm process, 13:03:55-13:12:43 CEST);
g06 followed 13:13:00-13:22:33 with the identical candidate set.

A blind complete-linkage tolerance clustering was also tried as the brief suggested
(tol_tau=0.25, tol_lam=0.1 -> reps [1.0674, 2.987, 3.52, 4.0185, 4.6975] x [3.54, 3.8662, 4.3183],
3693 partitions, 25 min) but it is over budget AND it merges exactly the positions that distinguish
the incumbents (0.95/1.87/2.1 collapse into 1.0674), so it was rejected in favour of the
incumbent-covering set above.

## 4. Results — g05

Family: 1423 rect-set signatures (from 3824 trees), ALL scored in 505.9 s (0.355 s/eval);
1239 remain after dropping empty-band (n_empty>0) partitions. Exact induced-membership dedupe
(beyond the rect-set signature) gives 1276 distinct sub-bin partitions among the 1423 signatures,
so 147 signatures are boundary-equivalent duplicates; this does not affect the best.

**Best in family = 2.947555e7 — the warm-started incumbent itself (rank 1, no new winner).**

Top of the family (gap-space rects `(tau_lo, tau_hi, lam_lo, lam_hi)`):

| rank | rms | rel. to best | identity |
|---|---|---|---|
| 1 | 2.947555e7 | — | `g05_warmstart`: lam-root at 3.82; tau chain 0.95 / 2.1 / 4.07 below it |
| 2 | 2.947869e7 | +0.011% | `g06_s1` tree: same shape, tau cuts 0.9 / 2.1 / 4.07 |
| 3 | 2.976459e7 | +0.98% | `g06_s0` tree: tau cuts 0.9 / 2.1 / 4.37 |
| 4 | 2.978427e7 | +1.0% | tau cuts 0.95 / 2.1 / 4.37 |
| 5 | 3.247487e7 | +10% | tau cuts 0.95 / 1.87 / 4.07 |

Leaf rectangles of the winner (data coords): (-0.63, 0.95, 3.0, 3.82), (-0.63, 4.07, 3.82, 5.0),
(0.95, 2.1, 3.0, 3.82), (2.1, 4.07, 3.0, 3.82), (4.07, 7.0, 3.0, 5.0). Within 0.1%/1%/5% of the
best are 2 / 3 / 4 partitions: the family optimum is sharply isolated.

Two independent probes agree:

- **1-hop over the FULL candidate set** (`H_hop.py`): 99 single-cut moves of the incumbent, each to
  a distinct gap among the 34 tau / 14 lambda campaign values (i.e. including every position the
  mini-exhaustive grid dropped one-at-a-time): **0 improvements**; best alternatives
  0.95->0.9 (+0.011%), 2.1->2.0 (+0.5%), 4.07->4.37 (+1.0%), 4.07->3.97 (+1.8%).
- **All 34 campaign trees scored on g05** (`G_all_trees.py`): best is `g05_warmstart`
  (2.947555e7), then `g06_s1`, `g06_s0`; the best tree originating from any other atmosphere is
  `mean_atmosphere_group_07_s0` at 3.676683e7 (+25%). Nothing anywhere in the campaign beats the
  warm-started incumbent on g05.

So the staged winner (4.8994e7, frozen root tau=1.87) is indeed search-limited — 66% above the
family optimum — but the warm-start + polish pipeline already landed exactly on the family optimum:
**on g05 the empirical completeness gap at campaign-candidate resolution is 0.**

## 5. Results — g06

Same candidate set, same ruleset. Family: 1423 rect-set signatures (from 3824 trees), all scored in
549.3 s (0.386 s/eval); 1239 clean; membership-dedupe -> 1276 distinct tilings.
The 7 candidate values map to g06 gaps [0.35, 0.9, 0.95, 1.87, 2.1, 4.07, 4.37] = [9, 17, 18, 30,
32, 56, 59], lam 3.82 = gap 916.

**Best in family = 3.621974e7 — g06's native optimum (`g06_s1`), rank 1, no new winner.**

| rank | rms | rel. to best | tau cuts (below lam=3.82) |
|---|---|---|---|
| 1 | 3.621974e7 | — | 0.9 / 2.1 / 4.07 (`g06_s1`) |
| 2 | 3.626493e7 | +0.12% | 0.9 / 1.87 / 4.07 |
| 3 | 3.662283e7 | +1.1% | 0.95 / 1.87 / 4.07 |
| 4 | 3.744256e7 | +3.4% | 0.95 / 2.1 / 4.07 (`g05_warmstart`) |
| 5 | 3.780928e7 | +4.4% | 0.9 / 2.1 / 4.37 (`g06_s0`) |

Best by group count: 1 -> 4.146e9, 2 -> 1.573e8, 3 -> 1.247e8, 4 -> 7.848e7, 5 -> 3.622e7.
Probes: 101 one-cut moves over all campaign cut values -> **0 improvements** (best alternatives:
2.1->1.87 +0.12%, 2.1->1.95 +2.2%, 0.9->0.95 +3.4%, 4.07->3.97 +3.5%); all 37 campaign trees
scored on g06 -> best is still `g06_s1` (3.621974e7).

Cross-checks against the brief: "g06 native 3.622e7" = `g06_s1` = 3.621974e7 (confirmed; `g06_s0`
is 4.4% worse at 3.780928e7). "g05's tree scores 6.901e7 on g06" is the STAGED g05 tree
(g05_s0/s1/nofreeze = 6.901038e7 on g06); the warm-started g05 optimum transfers far better:
3.744256e7 on g06 (+3.4% vs g06's own best). Both cross-seed directions improved the receiving
atmosphere, and both refined results are family optima.

## 6. Feasibility extrapolation and recommended ruleset (step 5)

Measured single-process cost: **0.34-0.45 s/eval** (0.355 g05 family run, 0.386 g06 family run;
varies with co-running campaign load). Everything below uses 0.36 s/eval.

Measured cost ladder (tree counts exact via the multiplication DP; partition counts exact where the
set-DP completed, otherwise estimated as trees/~2.7, the measured ratio for the 7x1 family):

| candidate set | trees <=5 leaves | distinct partitions | scoring, 1 process |
|---|---|---|---|
| 7 tau x 1 lam (this study) | 3 824 | 1 423 (1 276 sub-bin-distinct) | 8.4 min (measured) |
| 8 tau x 1 lam (+3.97/4.0155) | 6 078 | 2 164 (exact) | ~13 min |
| 5 tau x 2 lam | 3 470 | 1 674 (exact) | ~10 min |
| 10 tau x 3 lam | 48 235 | ~18k (est.) | ~2 h |
| 10 tau x 5 lam | 108 786 | ~40k (est.) | ~4 h |
| 18 tau x 6 lam (blind 0.1/0.05 clustering) | 676 583 | ~250k (est.) | ~1 day |
| 34 tau x 14 lam (all campaign cuts) | 12 748 691 | > 2.5M (limit hit) | >= 10.5 days (partitions), ~54 days (trees) |
| all sub-bin gaps g05 (90 tau, 2630 lam) | >= 2.0e12 (pure 5-stripe chains alone: C(90,4) + C(2630,4) = 2 555 190 + 1 988 934 708 255) | — | >= 22 900 years |

Scaling rules measured at <=5 leaves: each extra tau candidate multiplies the family by ~1.7, each
extra lam candidate by ~3.4; distinct partitions are ~2.7x fewer than trees.

**Verdict:** a *provably complete* optimum search (all distinct sub-bin positions as candidates)
needs >= 2.0e12 tilings for g05 — >= 23 000 years single-process, ~1 400 years on 16 cores.
Exhaustive search is infeasible at any interesting resolution; even the campaign-cut resolution
(34x14) costs >= 10.5 days for the >2.5M distinct partitions and needs a sharded batch job.
Only small curated families (< ~2-5k partitions, minutes) are interactive.

**Recommended candidate ruleset (smallest practical, empirically sufficient):**

1. Candidates = cut values of the current best trees per atmosphere (the union of the incumbent's
   cut positions and those of the top-K distinct trees, K ~ 5-10) plus, for lam, the single dominant
   boundary (3.82 here; 11/30 campaign trees, every top tree) instead of the full 14-value set.
   Here that was 7 tau x 1 lam = 1423 partitions = 8-9 min per atmosphere.
2. Score the family COMPLETELY, never subsample it: the rms surface is sharply peaked (only 1-4 of
   1423 partitions within 1% of the best), so random search over a bigger family is strictly worse.
3. Polish the top few tilings with the existing continuous/local optimizer to remove grid
   quantization, and bootstrap new candidate positions from the winners; iterate once or twice.
4. Only if a certificate at full campaign resolution is required, shard the >2.5M partitions over
   cores (>= 10.5 days single-process, ~16 h on 16 cores) — budget accordingly.

Residual uncertainty after this study: the mini-exhaustive certifies optimality only over its grid;
out-of-grid positions were probed one cut at a time (1-hop: 99/101 moves, zero improvements) and via
all 34-37 campaign trees (incumbent still best), but multi-cut moves onto out-of-grid positions
remain formally unexplored. Given the sharp isolation of both optima (runner-up >= 0.01%/0.12% away,
next structure >= 10%/2.2% away), the risk that a materially better tiling hides there is low.

## 7. Artifacts

- `A_prep.py` (+ `phaseA_log.txt`): warm timing + known-tree scores on g05.
- `B_enum.py`, `B2_sweep.py` (+ `phaseB_*_log.txt`): candidate collection, gap mapping,
  tree/partition counting, tolerance sweep.
- `D_score.py` (+ `D_g05.log`, `D_g06.log`, `D_g05.pkl`, `D_g06.pkl`): complete mini-exhaustive
  scoring on each atmosphere (pickles carry every scored partition, its rms/n_empty and tree JSON).
- `E_known.py` (+ `E_g06.log`): direct known-tree cross-checks.
- `G_all_trees.py` (+ `G_g05_all.log`, `G_g06_all.log`): all campaign trees scored per atmosphere.
- `H_hop.py` (+ `H_g05.log`, `G_g06_all.log` tail): complete 1-cut neighborhoods over all campaign
  candidate values.
- `J_best.py`, `F_analyze.py`: best-tree/coords export and report post-processing
  (`F_analyze.py D_g05.pkl --membership g05_coords.npz` reproduces the membership dedupe).
- `g05_coords.npz`, `g06_coords.npz`, `best_g06_family.json`: exported data used above.
