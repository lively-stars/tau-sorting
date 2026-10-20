# Study B — Complete / certifying search algorithms for the g05 frozen-root failure

Atmosphere `models/mean_atmosphere_group_05.dat` ("g05"); objective `qrad_core.score_binning`
rms of Δ(Q/ρ) vs the full-ODF reference, leaf cap 5, `nSplits = 3` (15 bands at 5 leaves).
**Scoring-window note:** the campaign's headline numbers use the CLI default window
log₁₀τ ∈ (−5, 3); my probes mostly used the full τ window (−0.63, 7). Both are reported side by
side in §1 so the numbers can be compared: the *same trees* give 4.89937e7 (campaign) /
4.29944e7 (full window) for the staged g05 winner, and 2.94756e7 / 3.06057e7 for the
warm-started one. All conclusions below are unaffected by the window choice, but basin *rankings*
shift slightly with it (§6.7).

Everything in this study is **read-only** w.r.t. the repo; artifacts live in
`/private/var/folders/.../T/opencode/g05g06_study/`. All runs are single-process, with the
`runs_atm5g` cross-seed campaign running concurrently (so timings are upper bounds).

**Best-known g05 binning at the end of this study:** 2.94756e7 (default window, the warm-start /
g06-shaped tree), i.e. what the campaign already reaches *via a cross-atmosphere warm start*;
the best cross-seed transplant in the full window is g07's tree at 2.98874e7. Every g05-internal
staged run stays at 4.89937e7.

---

## 0. Verdicts

| Question | Verdict |
|---|---|
| **T1** — exact global over the full ≤5-leaf guillotine space | **Impossible.** ≥ 2.1 × 10¹² tilings (λ-chain sub-family alone); ≥ 2 × 10⁴ years at 0.31 s/eval. Guillotine DP is blocked by a non-separable objective, and **no** admissible pruning bound exists (refinement is *not* monotone — measured, §3.3). |
| **T2** — exact over a stated restricted family | **Feasible.** All 92 canonical root τ cuts × the existing pipeline = 107 k evals ≈ **9.6 h** (or ≈ **1.2 h** with a reduced per-branch budget). Kills the g05-class blindness by construction. The λ axis is the obstacle to completeness: 2672 canonical λ cut positions. |
| **T3** — certified local optimality | **Cheap for τ** (92 evals ≈ 29 s per τ cut), **expensive for λ** (2671 evals ≈ 14 min per λ cut). Practical certificate (τ-complete + λ on a stated coordinate set) ≈ 300 evals ≈ 2 min per fixed point. Pairwise τ×τ sweeps: 8.5 k evals ≈ 45 min. |
| Does the existing beam/topo with its move set give a de-facto guarantee? | **No.** `--no-freeze-top` (1533 evals, freeze disabled) still returns *exactly* 4.89937e7 while the g06-shaped tree scores 2.97646e7 on g05. The move repertoire's reach, not only the frozen flag, is the blocker. |
| Incremental fast path in the code? | None today. Every eval re-runs assign → sort → split → band-average → RTE. But the profile (§1.3) shows **95 % of the cost is the band-average and only 0.4 % is the RTE**, so per-leaf band-table memoization is the right speed-up (~2.5× on single-cut sweeps). |

---

## 1. Measured cost

### 1.1 The campaign's own runs (same machine, contended)

| run | evals | wall | s/eval | final rms (default window) |
|---|---|---|---|---|
| `mean_atmosphere_group_05_s0` (staged, frozen root) | 1166 | 376.01 s | 0.3226 | 4.8994e7 |
| `mean_atmosphere_group_06_s0` | 1225 | 389.06 s | 0.3176 | 3.7809e7 (on g06) |
| `mean_atmosphere_group_05_warmstart` (from the g06 tree) | 461 | 143.41 s | 0.3111 | **2.9476e7** |
| `mean_atmosphere_group_05_nofreeze` (freeze off) | 1533 | 480.30 s | 0.3134 | 4.8994e7 (no escape) |

### 1.2 My warm-process probe (`exp_main.py` S1)

10 evals of the g05 winner + 10 slightly perturbed trees: **mean 0.614 s, median 0.432 s,
min 0.351 s, max 1.491 s** — the spread is the background campaign's CPU load, not
`score_binning` variance.

**Cost model used in this report: t_eval = 0.32 s (uncontended, campaign rate) to 0.43 s
(median under contention).** ⇒ 1 × 10⁴ evals ≈ 53–72 min; 1 × 10⁵ evals ≈ 9–12 h.
(The "~3 s/eval" in the module docstring/README is 10× stale.)

### 1.3 Where the time goes (`profile_g05.txt`, 3 evals, 1.417 s total = 0.47 s/eval)

| stage | cumtime | share |
|---|---|---|
| `tausort.calculate_tau_bin_opacities` (band averaging, incl. 13 500 `einsum` calls = 15 bands × 300 T-levels × 3 evals) | 1.354 s | **95.6 %** |
| — of which the `einsum` gathers | 0.649 s | 45.8 % |
| `rte.solve_rte` (the 15-band RTE solve) | 0.006 s | **0.4 %** |
| `build_split_band_index` | 0.003 s | 0.2 % |
| `_qrad_from_table` (interp onto the atmosphere + Q assembly) | 0.013 s | 0.9 % |

This overturns the usual assumption ("each evaluation is a full RTE solve"): **the RTE is
negligible; the band-average over the ODF sub-bins is the whole cost.** Consequences for the
algorithm design are in §5.4 and §8.

---

## 2. Search-space anatomy

Measured (`exp_main.py` S4):

* **2671** sub-bins inside the window (of 3936).
* **τ axis: 92 distinct coordinates** in-window (0.000 … 3.933). `tau_at_lam1` snaps to the
  150-level τ_Rosseland profile, so the τ coordinates are discrete and coarse
  ⇒ **93 canonical cut positions**.
* **λ axis: 2671 distinct coordinates** (12 sub-bins per λ bin) ⇒ **2672 canonical cut
  positions**. A cut anywhere inside a gap gives the identical partition (and identical score).
* The score is a **function of the partition only** (each leaf's member set fixes its sorted
  opacity curve → low/mid/high → 3 band means → the RTE table).

Family sizes on canonical coordinates:

| family (5 leaves = 4 cuts) | size | cost @0.32 s/eval |
|---|---|---|
| τ-chains | C(92,4) = 2 794 155 | 10.3 days |
| λ-chains | C(2671,4) ≈ 2.1 × 10¹² | ≥ 2 × 10⁴ years |
| all ≤5-leaf guillotine tilings | ≥ 2.1 × 10¹² | ≥ 2 × 10⁴ years |
| all candidate rectangles (leaves) | C(92,2)·C(2671,2) ≈ 1.5 × 10¹⁰ | — |
| 1D-complete sweep, one τ cut | 92 | 29 s |
| 1D-complete sweep, one λ cut | 2671 | 14 min |

**Why the staged path is blind** (all in `qrad_optimize.py`): the staged path freezes the top
seed cut (`freeze_tau_cuts` L1376, called L1699/L1716). Frozen cuts are never moved
(`_tree_position_search` L565-566, `_refine_node` L611-612) and never removed
(`_subtree_guarded` L797-804, `_iter_removable_with_path` L814) → neither polish, beam nor
topology can undo the root. On g05 the staged root lands at τ = 1.87 while the good basin needs
the τ stack **inside the λ < 3.82 column** with the separating τ cut at ≈ 2.3–4.4 (g06 winner:
root τ@4.37, λ@3.82, τ@0.9/2.1 → rects
`[(−0.63,0.9,3,3.82), (0.9,2.1,3,3.82), (2.1,4.37,3,3.82), (−0.63,4.37,3.82,5), (4.37,7,3,5)]`).
Measured on g05 in the default window: staged winner **4.89937e7**, g06 tree **2.97646e7**,
g06 tree refined on g05 (warmstart) **2.94756e7** — 40 % better, and the warm-start run improved
its seed by only 0.0 % (461 evals), i.e. the g06-shaped tree is already locally optimal for the
existing move set. The campaign's own winner set even contains a 2.98874e7 tiling for g05
(g07's tree, full window) that its g05 runs never find.

Also measured: `nofreeze` (freeze disabled, 1533 evals, extra topo moves) returns exactly the
same 4.89937e7 → **the failure is not (only) the frozen flag; the move repertoire cannot cross
basins either** (position steps ≤ 0.10, splits at 0.35/0.5/0.65, TRANSPLANT within a column).

---

## 3. T1 — exact global over the full ≤5-leaf space

**3.1 Enumeration.** The λ-chain sub-family alone (2.1e12 tilings) puts full enumeration at
≥ 2 × 10⁴ years; the τ-chain sub-family alone is 10.3 days; and these are *lower bounds* on the
real space. No dedup shrinks this materially (distinct cut tuples generically give distinct
partitions; measured dedup in a 60-chain sample: 40 distinct / 60 = 1.5× only, §6.5).

**3.2 DP is blocked.** A guillotine DP needs the objective to decompose over sub-rectangles:

F(P) = ‖Σ_{b ∈ bands(P)} Q_b(z) − Q_ref(z)‖_{rms,z},  Q_b = R(κ_b),  κ_b = band mean over the leaf's members.

`R` is the RTE (`rte.Solver`), and `_qrad_from_table` **sums `q_per_band` over bands before
forming the residual**. F is therefore a quadratic form in the per-band heating curves with
cross terms: F(P₁ ∪ P₂) is not a function of F(P₁), F(P₂). There is no per-leaf cost whose
combination reproduces F, and no per-leaf "reference" to score a sub-rectangle against
(`Q_ref` is a single function of depth). Bellman's principle fails at the first step, for any
leaf-bookkeeping variant of the objective.

**3.3 No admissible bounds (this is the killer).** Branch-and-bound would need a valid lower
bound on the residual achievable by any partition of a rectangle. That requires monotonicity
under refinement/merging. **Tested and false** (`exp_main.py` S5c — split the g06 winner's
widest leaf repeatedly and score):

```
0 splits  (g06 winner, 5 leaves)  rms = 3.0191e7
1 split   (+1 leaf, on tau)       rms = 5.1272e7   REFINE-WORSENED  (+70%)
2 splits  (+2 leaves)             rms = 5.1274e7   REFINE-WORSENED
3 splits  (+3 leaves)             rms = 9.3183e7   REFINE-WORSENED  (+209%)
```

Refinement *hurts* here (the same is visible in the campaign: 8-group runs plateau near 9.6e7
vs 4.87e7 at 5 groups). Merging is equally non-monotone (a merge removes the λ split that the
good basin lives on). So the only admissible bound is vacuous (0 ≤ rms), and B&B degenerates
to full enumeration.

**T1 verdict: a global optimality certificate for the rms objective does not exist at any
affordable cost — the objective is non-separable and non-monotone. The honest ceiling is
exactness over a *stated* family (T2) plus certified fixed-point properties (T3).**

---

## 4. T2 — exact over a stated restricted family

### 4.1 T2a — "staging-complete": all canonical root τ cuts

Enumerate the 93 (92 feasible) canonical root τ cuts, run the existing seed → polish → grow →
topo path inside each branch (no root freeze; `freeze_top=False`), keep the global best.

* Full-strength per branch (the real staged pipeline): 92 × 1166 evals = **107 k evals**;
  @0.32 s ≈ **9.6 h**; @0.43 s ≈ 12.9 h.
* Reduced per branch (~150 evals: seed + τ/λ polish + beam grow, exhaustive fine grid only for
  the τ-only top-3 branches): **≈ 14–16 k evals ≈ 1.2–2.2 h**. This is the recommended variant.
* **Guarantee**: no root-τ-cut basin is excluded a priori; the g05 failure (root 1.87 vs needed
  ≈ 2.3–4.4 with a λ allocation) cannot happen. **Not** covered: partitions whose canonical tree
  has a λ root; per-branch optimality remains heuristic.
* Extra evidence: the campaign's own winners show the root is where the qualitative decision
  lives — all 28 winners have a τ root, and the τ-axis positions of the winners span 41 distinct
  values (§6.4), i.e. the search *can* reach other roots when a seed hands it one (warm start),
  it just cannot discover them from the staged seed. Note also (§6.5) that once the λ allocation
  is in place the root position is only moderately sensitive (3.0–3.7e7 across feasible grafts) —
  so the per-branch scan **must** include the allocation moves (`_grow_tree` beam + TRANSPLANT/
  REALLOC in `_topology_search`), not merely a 1D root position sweep.

### 4.2 T2b — coordinate-set-complete enumeration (cheap, exact inside a stated set)

Family: all 5-leaf τ-chains whose cuts lie in P_τ = {campaign winner τ cuts ± {0.15, 0.30}}
snapped to canonical gaps (|P_τ| = 25 here ⇒ 3899 feasible chains); λ cuts from P_λ = campaign λ
positions. Cost: 3899 evals × 0.43 s ≈ **28 min**. Guarantee: **exact minimum inside P**.

Measured partial result (`exp_main.py` S6 — I hit my own 950-eval safety cap, so the run is
**not** a completed certificate and I report it as such): the best of the first 950 scored
τ-chains is **7.93e9**, i.e. *catastrophic* compared to the 2D trees (2.8–4.3e7). Reason visible
in the enumeration: τ-chains concentrate cuts in a narrow τ range and the top leaves lose their
sub-bins; the good solutions all need a λ cut (`λ ≈ 3.82`). **Conclusion: a τ-chain-only
"complete" family is worthless here — T2b/T2a must enumerate mixed topologies (τ root × λ cut),
which is exactly the shape of every campaign winner.** This is worth stating loudly, because it
kills the tempting shortcut "just enumerate all τ cut tuples".

### 4.3 T2c — topology × position over pruned coordinate sets

Family: all ≤5-leaf guillotine trees with cuts in P_τ × P_λ, deduped by exact partition
signature. Size grows as |P_τ|^a·|P_λ|^b over the 4 cuts; with |P_τ| = 25 and |P_λ| = 13 the
mixed shapes are O(10⁴–10⁵) trees ⇒ 44 min–8.6 h at 0.43 s/eval, reducible ~2× by the eval memo
(§6.3 shows memo hit rates of ~50 % in sweeps). Exact inside the stated family only.

---

## 5. T3 — certified local optimality

### 5.1 1D-complete sweeps

For a cut at canonical position p, the partition (and score) is piecewise constant in p, changing
only when p crosses a coordinate. A sweep over *all* canonical positions inside the cut's span is
therefore a **complete** search over that cut's position: if no position improves, no position
improves for that cut, period. Costs:

* τ cut: 92 evals ≈ 29–40 s.
* λ cut: 2671 evals ≈ 14–19 min.
* Full 1D fixed point of a 5-leaf 2D tree (2 τ + 2 λ cuts, one pass): ≈ 5.5 k evals ≈
  **29–40 min**; a second pass for safety ≈ 1 h.
* Scoped certificate (τ-complete + λ on a stated ~60-position coordinate set):
  ≈ 2·92 + 2·60 = **≈ 304 evals ≈ 2 min**, repeatable for every campaign winner.

### 5.2 Pairwise sweeps (coupled cuts)

| pair type | positions | evals | time @0.43 s |
|---|---|---|---|
| τ × τ | 92² | 8464 | ≈ 1 h |
| τ × λ | 92·2671 | 246 k | ≈ 29 h |
| λ × λ | 2671² | 7.1e6 | ≈ 36 days |

⇒ only τ×τ pairwise sweeps are affordable; τ×λ must be scoped to a coordinate set. Recommend:
pairwise τ×τ on the top-3 winners + the triples (root τ, λ cut, τ inside the column) which are the
actual coupled decision in every winner.

### 5.3 Does a τ-sweep escape the g05 trap?

Measured (`exp_main.py` S5b; ≤8 canonical positions per cut, coarse): g05 winner 4.2994e7 →
4.2836e7 (−0.4 %, no escape); g06 tree on g05 3.0191e7 → **2.8289e7** (−6.3 %, i.e. the
warm-started tree is not even a coarse-1D fixed point). In the *default* window the warm-start
run's own 461 evals only gained 0.0 %, so the two statements are consistent: 1D sweeps find small
improvements; they do not change basins. Basin changes need the root/λ re-allocation (T2a).

### 5.4 Incremental fast path? (checked in the code)

* `qrad_core.score_binning` recomputes everything per call: `assign_tree` →
  `sort_weighted_opacity_per_tau_bin` → `build_split_band_index` →
  `calculate_tau_bin_opacities` → RTE. The only reuse is the **edge-independent** `inv` cache
  (`band_pre`, `kappa_total`, `odf_submajor`, `cont_submajor`, `lt/lp`) and `reference()`.
* The profile says the band-average loop is 95 % of the cost, so an *RTE* fast path is worthless.
  The productive one is **per-band (per-leaf) table memoization**: a band's `[nT, nP]` table
  depends only on its member sub-bins, so in a single-cut sweep only the 2 leaves adjacent to the
  moved cut need recomputation (≥ 2.5× at 5 leaves, more at higher leaf counts), and an
  eval-level memo on the partition signature removes the ~50 % duplicate evaluations the sweeps
  produce (§6.3). `numpy.einsum` is 46 % of one eval and is called per (T, band): batching the
  per-leaf gathers would also cut overhead.
* Risk to note before any enumeration: `_tree_signature` rounds rectangle coordinates to 3
  decimals, so two genuinely different partitions can collide. Enumeration/certificates must use
  the **exact** partition signature (sub-bin → rank tuple), not the rounded one.

---

## 6. Measurements on g05 (this study's own runs)

### 6.1 Tree scores on g05 (`exp_main.py` S3; full window −0.63…7)

| tree | rms (full win.) | rms (default win. −5…3) | root | leaves |
|---|---|---|---|---|
| `mean_atmosphere_group_05_s0` (staged) | 4.29944e7 | **4.89937e7** | τ@1.870 | 5 |
| `mean_atmosphere_group_05_nofreeze` | 4.29944e7 | 4.89937e7 | τ@1.870 | 5 |
| `mean_atmosphere_group_05_warmstart` | 3.06057e7 | **2.94756e7** | τ@4.070 | 5 |
| `mean_atmosphere_group_06_s0` | 3.01914e7 | **2.97646e7** | τ@4.370 | 5 |
| `mean_atmosphere_group_06_s1` | 3.01949e7 | — | τ@4.070 | 5 |
| `G2_1D_s0` | 4.30480e7 | — | τ@4.870 | 5 |

### 6.2 Canonical 1D-sweep sizes per tree (τ / λ positions)

`g05_s0`: 93 (root τ) + 2672 (λ) + 90 (τ) + 4 (τ) = **2859 positions** for one complete pass
≈ 20 min. `g06_s0`: 93 + 2672 + 93 + 7 = 2865. The λ nodes dominate every complete pass —
restricting the λ coordinate set is what makes certificates practical.

### 6.3 Sweeps-to-fixed-point with memoization (`exp_main.py` S5b)

| start | rms before | after | fresh evals | memo hits | wall |
|---|---|---|---|---|---|
| g05 winner | 4.2994e7 | 4.2836e7 | 24 | 15 | 10.6 s |
| g06 tree (on g05) | 3.0191e7 | **2.8289e7** | 35 | 34 | 15.2 s |
| g05 nofreeze | 4.2994e7 | 4.2836e7 | 0 | 39 | 0.0 s (all memoized) |
| synthetic τ-chain [1.0,1.5,2.0,2.5] | 8.97e9 | 8.97e9 | 5 | 2 | 0.2 s |

Memo hit rate ≈ 50 %; the two mirror trees (g05/nofreeze) dedupe to one partition. The
partition signature memo is therefore both a speed-up and the natural "basin counter".

### 6.4 Campaign-winner statistics and basin multiplicity (`exp_main.py` S4, `basins_and_rootlandscape.py`)

28 winner trees; **41 distinct τ cut positions** (0.185 … 4.97); **13 distinct λ cut positions**
(3.48 … 4.36, i.e. all λ structure lives in the λ ≈ 3.5–4.4 well). **28 runs → 20 distinct
partitions.** Scored on g05 (full window), they spread over 2.99e7 … 1.49e8:

| tree (on g05) | rms full window | default window | root |
|---|---|---|---|
| `mean_atmosphere_group_07_s0` | **2.98874e7** | 3.67668e7 | τ@4.67 |
| `mean_atmosphere_group_06_s0` | 3.01914e7 | **2.97646e7** | τ@4.37 |
| `mean_atmosphere_group_05_warmstart` | 3.06057e7 | **2.94756e7** | τ@4.07 |
| `mean_atmosphere_group_05_s0` (staged) | 4.29944e7 | 4.89937e7 | τ@1.87 |
| `mean_atmosphere_group_09_s0` | 1.09596e8 | 2.14340e8 | τ@4.97 |

Two lessons: (i) the campaign *already contains* 30–40 %-better tilings for g05 than the ones
its g05 runs produce — the search's problem is discovery, not the objective; (ii) **basin
rankings are window-dependent** (g07 vs g06/warmstart swap order between windows), so any
portfolio that ranks candidates on one window must re-rank on the target window.

### 6.5 Complete canonical root-τ landscape (`basins_and_rootlandscape.py`)

* **All 92 canonical root τ cuts, 2-leaf τ-only trees** (one eval each, 52 s total): the τ-only
  landscape never beats **9.43e7** (best at root 1.58), with a plateau at 2.75e8 for roots near 0
  and a cliff to 4.3e8–6.4e8 for roots ≥ 2.86. So τ-only solutions are capped ~3× above the real
  optimum → **the λ cut is not optional**, and a τ-cut-only enumeration family (T2b τ-chains) is
  worthless here (§4.2 confirms: best of 950 τ-chains = 7.9e9).
* **Root-complete × g06 inner shape** (the g06 lo-subtree grafted under every feasible root):
  feasible roots 2.86 and 3.93 → rms 3.73e7 and **3.02e7**. Only two roots are feasible for this
  graft because the graft's inner τ cuts constrain the parent's span; this is a property of the
  graft, not of the space. It does show that once the *allocation* (λ cut + τ stack inside the
  λ < 3.82 column + one undivided leaf spanning the full window) is present, the root position
  matters only moderately (3.0–3.7e7).

**Interpretation for the fix:** the staged path's fatal choice is not merely a numeric root
position — it is the *allocation* decided early (τ depth spent on a τ-only chain rooted at 1.87)
which the frozen root then makes permanent. T2a must therefore enumerate root cuts **and** run an
allocation-capable per-branch search (grow + topo inside the branch), not just sweep a root
position.

### 6.6 Restricted-family enumeration (`exp_main.py` S6)

|P_τ| = 25 (campaign cuts ± neighbourhood, snapped) → 3899 feasible 5-leaf τ-chains;
950 scored (safety cap) → best 7.93e9; partition dedup in the sample 40 distinct/60. **The
τ-chain family is not where the answer lives** (see §4.2). Cost of the complete 3899 chain
enumeration would have been ≈ 28 min.

### 6.7 Windows matter

g06 tree vs warm-start tree swap order between the two scoring windows (3.0191e7 vs 3.0606e7 in
the full window, 2.9765e7 vs 2.9476e7 in the default one). Any cross-atmosphere portfolio (the
campaign's warm starts) should re-rank inside the *target* window — a one-line caveat that this
study verified rather than assumed.

---

## 7. Ranked portfolio

Wall times use t_eval = 0.32–0.43 s/eval.

| # | Entry | Guarantee | evals | wall | risk |
|---|---|---|---|---|---|
| 1 | **T2a root-τ-complete staging**, reduced per-branch pipeline (seed → polish → beam grow → topo, i.e. **with the λ-allocation moves**, no root freeze) | Coverage: no canonical root τ cut is excluded (kills the g05 class). Not global (λ roots, per-branch heuristics). | 14 k–16 k | **1.2–2.2 h** | Low: loop + budget split over existing `_refine`/`scan_bottom_fine_grid`. |
| 2 | #1 + **T3 scoped certificate on the winner and on every branch winner** | "No single-cut change improves" within τ-canonical + stated λ set (~300 evals/fixed point). | +0.3 k–3 k | +2–13 min | Low: sweep driver + `certificate.json`. |
| 3 | **T2b coordinate-set-complete enumeration** (P from campaign winners ± neighbours, *mixed* shapes, exact signature dedup) | Exact minimum inside the stated finite family; runnable today. | 0.2 k–4 k | 1–28 min | Low; small family, main value = safety net + diversity. |
| 4 | **K-start portfolio of 1D fixed points** (seeds = branch winners + campaign winners, memoized) | Best of K certified 1D fixed points. | 5 k–30 k | 26 min–3.5 h | Medium (budget plumbing, checkpointing). |
| 5 | **Pairwise τ×τ sweeps** on the top winners | "No 1- or 2-τ-cut move improves" (λ held). | ≈ 8.5 k/pass | ≈ 1 h | Medium (naive cost; memo helps). |
| 6 | **T2c topology × position enumeration** over pruned P_τ × P_λ | Exact over the stated family (all topologies). | 10 k–100 k | 1–12 h | Medium (family must be stated, signature dedup mandatory). |
| 7 | Surrogate prefilter + exact top-K | None ("screened"); fidelity unproven — the profile shows the expensive part *is* the physics, so a faithful surrogate is hard: **high risk of silently losing the optimum**. | — | 1–3 h | High. |
| 8 | Exact global (T1) | — | ≥ 2.1e12 | ≥ 2e4 years | Impossible. |

**Recommended minimum fix: #1 + #2 + #3** ≈ 1.5–2.5 h per atmosphere, single process, reusing
essentially all existing machinery.

---

## 8. Implementation plan for `qrad_optimize.py` (PROPOSALS ONLY — nothing in the repo changed)

**New pure helpers**

1. `canonical_coords(inv, axis, window, min_gap)` → sorted distinct coordinates + gap midpoints
   (τ ≈ 93, λ ≈ 2672 cut candidates). Testable without an ODF (needs only `inv["tau_at_lam1"]`,
   `inv["wl_centers"]`).
2. `partition_signature(tree, inv)` → exact `tuple[int]` (relabel `assign_tree` output by first
   occurrence). Use everywhere instead of `_tree_signature` (keep the rounded one for logging).
3. `root_tau_branches(tau_window, lam_window, coords, *, min_gap)` → one seed tree per canonical
   root τ cut, filtered by `_tree_feasible` and by "both children non-empty"; optional
   τ-only pre-screen to skip hopeless branches.
4. `complete_1d_sweeps(tree, *, coords_tau, coords_lam, cost_tree, rounds)` → 1D fixed point +
   a `certificate` dict `{path: (axis, span, n_positions, best_gain)}` and an explicit `scope`
   string.
5. `enumerate_family(coords_tau, coords_lam, shapes, max_leaves)` with `MemoEvaluator(cost_fn)`
   (dict on `partition_signature`, hit/miss counters) — powers #3 and #4 above.
6. Optional but high-value: `LeafTableCache` — memoize each band's `[nT, nP]` table by its member
   set (hook inside `calculate_tau_bin_opacities` / a new `cache=` kwarg on
   `qrad_core.score_binning`). The band loop is already per-band, so the hook is local and
   numerics are unchanged. Expected ~2.5× on single-cut sweeps (95 % of the cost is there, §1.3).

**Hooks in `optimize_qrad`**

* After the staged seeding block (before `_refine(btree)`, ~L1801): the root-complete loop
  ```
  if root_complete:
      for seed in root_tau_branches(...)[:max_branches]:
          cand, c = _refine(seed, budget=_Budget(max_evals=branch_evals, ...))
          keep global best; log (branch position, cost) for the coverage report
  ```
  `freeze_top` must be forced **off** inside that loop (never freeze the root while scanning
  branches); keep `freeze_top=True` only for the legacy single-seed path.
* After the final polish: run `complete_1d_sweeps`, write `certificate.json` next to the tree,
  print `"1D-complete over 92 τ positions; λ scope = {...}; no single-cut improvement"`.
* New CLI flags: `--root-complete/--no-root-complete`, `--root-branch-evals`, `--root-branch-max`,
  `--certify/--no-certify`, `--certify-lambda-scope {bin,coords,campaign}`,
  `--coords-from 'trees/**/*.json'`, `--enumerate-family {none,tau-chain,mixed,all}`,
  `--memo/--no-memo`.
* **Coverage/scope report** in every run result (and in the webapp job payload): #canonical root
  branches tried / available, #distinct partitions evaluated, #distinct 1D fixed points,
  certificate scope. Without this a good run is indistinguishable from a lucky one — which is
  exactly the failure mode of Problem 1 in `problem.md`.
* Small hygiene fix: `_tree_signature` (3-decimal rounding) → exact signature before any
  enumeration/certificate code relies on it.

**Honest distance from true global optimality.** After this plan, a run may claim: (a) *no root τ
cut was excluded* (T2a); (b) *no single-cut improvement exists in the swept scope*
(τ-canonical, λ on a stated set) for the returned tree and for each branch winner (T3);
(c) *exact optimality inside the enumerated finite family* (T2b/c). It may **not** claim the
global optimum: λ-rooted topologies are not enumerated by T2a, λ positions enter only via finite
coordinate sets, per-branch searches are still local (a branch can hide a basin its refine path
never enters), and pairs beyond τ×τ are unswept. Closing that requires either full enumeration
(≥ 2.1e12 evals — impossible) or a separable relaxation of the rms with a valid lower bound —
none exists, because the objective is a non-monotone norm of a sum of per-band heating curves.

---

## 9. Reproduce

```bash
cd /Users/cernetic/tau-sorting/tau-sorting
PYTHONPATH=. uv run python .../g05g06_study/exp_main.py                  # cost, counts, sweeps, chains
PYTHONPATH=. uv run python .../g05g06_study/basins_and_rootlandscape.py   # basins + complete root-τ landscape
PYTHONPATH=. uv run python .../g05g06_study/window_check.py               # campaign window vs full window
```

Artifacts: `exp_main.py`, `basins_and_rootlandscape.py`, `time_eval.py`, `window_check.py`,
`profile_g05.txt`, `rootsweep_*.json`, `window_scores.txt`.
(Other files in the same temp dir — `A_*`, `B_enum.py`, `B2_sweep.py`, `D_*` — belong to the
sibling studies of this three-part investigation, not to this study.)
