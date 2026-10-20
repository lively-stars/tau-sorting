# Study A (structure & formalization) — objective dependence, sub-bin geometry, exact space sizes, global-minimum semantics

Scope: repo `/Users/cernetic/tau-sorting/tau-sorting` (read-only). All scratch artifacts live in this
directory (`/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study`):

| file | contents |
|---|---|
| `A_probe.py`, `A_probe_log.json`, `A_probe_stdout.txt` | E1–E6 objective-dependence probe on g05 |
| `A_counts.py`, `A_counts.json`, `A_counts_stdout.txt` | coordinates for g05/g06/G2_1D + exact space counts |
| `A_demo2.py`, `A_demo2.json` | hidden-position exhibit (i_bot vs band mask), per-band cost, polish reach |

Config used everywhere: tree window τ(−log10 τ) ∈ [−0.63, 7], λ(log10 λ/Å) ∈ [3, 5]; `min_gap_tau = 0.15`,
`min_gap_lam = 0.10`; leaf cap 5; `rms` metric; score window `qrad_core.WINDOW = (−5, 3)` in log10 τ_Ros;
`min_opacity_delta = 1.0`; `smooth_window = 15`. Warm single-process `score_binning` cost on this box under
the running cross-seed campaign: **0.34–0.45 s/eval** (reproduced; the campaign's ~2.5 s figures are
contention). Known scores reproduced: staged g05 winner **4.899371e7**, g06 tree on g05 **2.976459e7**
(`_s0`) / **2.947869e7** (`_s1`), g05 warm-start **2.947555e7**; all with `n_empty = 0`,
`assigned = 2631/3936`.

---

## 0. Verdict box (the numbers that matter)

1. **The score is a function of one thing only: the final band mask** — the assignment of the 2631
   in-window sub-bins to the ≤ 3·n_groups bands. Cut positions enter *only* through the mask
   (membership + the bottom layer index of each leaf). Evidence: §1.
2. **Piecewise constant in every single cut position**, steps only at
   * τ: the level thresholds `−log10 τ_Ros[k]` (150 levels; **92** of them inside the window for g05), and
   * λ: the distinct sub-bin λ coordinates (**2631** in-window values).
   So cut positions **can be canonicalized** to gap classes: **90** usable τ positions and **2434** usable λ
   positions (g05, full window, min-gap applied). 5 real trees snap to class midpoints with *bit-identical*
   rms.
3. **Space sizes** (labeled guillotine trees, cap 5): 274 tree shapes for 2..5 leaves
   (Catalan(k−1)·2^(k−1): 2, 8, 40, 224). With the real canonical coordinates:
   * τ-only 5-leaf family: **2 103 525** placements (exact, min-gap + non-empty) — *enumerable* (8.3 days
     naïve at 0.34 s/eval; ≈ 1–2 h with the band-table decomposition of §4).
   * λ-only 5-leaf family: **6.71e11** placements — not enumerable (7 200 years naïve).
   * all-shape product upper bound (g05): **9.1e15** placements; the staged family alone ≈ **1.8e9**.
   * distinct τ-only *partitions*: C(90,4) = 2 555 190 (vs 2 103 525 min-gap-feasible placements).
4. **Achievable guarantees**: (i) *canonical single-cut certificate* (no single cut move improves, over
   **all** canonical positions) costs Σ over cuts of the class counts — for the g05 staged winner
   (3 τ + 1 λ cuts): 3·90 + 2434 ≈ **2704 evals ≈ 0.3 h** (a 2 τ + 2 λ tree ≈ 5048 evals ≈ 0.6 h);
   (ii) *exact global optimum of the τ-only cap-5 family* is feasible (≈ 1.3e4 band-table builds + 2.1e6 cheap compositions ≈ 1.5 h);
   (iii) an exact global optimum over the general 2-D cap-5 space is **provably out of reach** by
   enumeration (≥ 6.7e11 placements for λ-only alone) and cannot be replaced by DP/branch-and-bound
   because the rms is *not* additive over leaves (only over bands). Any "guarantee" claim must therefore
   name a family or a move set.
5. For the g05 issue specifically: freezing the root is **not** the blocker for the staged tree —
   a *complete* sweep of the root τ cut over all 90 canonical positions leaves the winner at τ = 1.8692
   (rms 4.899371e7 = the current value; 89 of 90 positions have distinct scores). The better basin needs a
   different topology/allocation, not a root move (§1.6).

---

## 1. Objective dependence: does the rms depend only on the induced partition?

### 1.1 End-to-end trace

`qrad_core.score_binning()` (qrad_core.py L456–614) → the whole pipeline:

| stage | code | what it consumes | position-sensitive? |
|---|---|---|---|
| group assignment | `tausort.assign_tree` (call L530) | `(y = −log10 τ_λ=1, x = log10 λ/Å)` per sub-bin + tree cuts + **raw** window | yes, but only via comparisons `coord < at` → **membership only** |
| descriptor | `build_group_specs_tree` (L531) | tree cuts + window, **τ-lo replaced by `clamped_top`** (L510) | yes: leaf rects (τ-lo/τ-hi) |
| per-leaf curves | `sort_weighted_opacity_per_tau_bin` (L534) | leaf members + leaf **τ edges only** (`group_tau_edges`) | yes: τ edges → `i_top`, `i_bot` (integer layer indices via `searchsorted(tau_full, 10^{-edge})`) |
| segmentation | `build_split_band_index` (L545) | **`sorted_weighted_kappa_bot` and `sort_idx_bot` only** | indirectly: uses `i_bot` (via the bottom Planck weight/κ), **never `i_top`** |
| band average | `calculate_tau_bin_opacities` (L558) | **`band_index` (the mask) only** + ODF/continuum | no |
| blend Eq. 12 | same, L2650–2654 | `tau_i = κ_ross·p/2.74e4`, `2^(−τ/0.35)` — per (T,p) | no |
| RTE + residual | `_qrad_from_table` (L221) → `rte.Solver` | per-band tables; bands solved **independently**, `q = Σ_b q_b` | no |
| scoring | L572–585 | `resid = (q − q_full)/ρ`, rms over the τ window | no |
| optimizer cost | `qrad_optimize.make_evaluator` L143 | `cost = |metric| · (1 + 0.75·n_empty)` | no |

**Conclusion (A1)**: the objective is exactly `F(mask)` where `mask` is the final per-sub-bin band index.
Cut positions influence the mask through (a) leaf membership and (b) each leaf's **bottom** layer index
`i_bot = f(leaf.τ_lo)`; `i_top` is computed but never reaches the score. Verified in code and numerically
(`A_probe_log.json → E6`: after moving only the deep τ cut, 9 of 15 bands — all bands whose member *sets*
were untouched — have **bit-identical** `q_per_band` rows; `q == Σ q_per_band` exactly).

### 1.2 The four suspected hidden dependences

* **`--min-opacity-delta` gate (default 1.0)** — dead code at the default: the gate fires only when
  `s_max/s_min < 1.0`, impossible for `s_min > 0` (and skipped otherwise); with `s_min ≤ 0` it is skipped too
  (tausort.py L2340–2348). Measured: rms(δ = 1.0) = rms(δ = 1.0 + 1e−9) = 4.899371e7; δ = 1e9 collapses
  groups (1.026903e8). ⇒ **no hidden position dependence**; the gate is mask-level (like the `n ≤ 10`
  low-split rule, which is also mask-level).
* **Empty bands** — an empty band gets `NaN` → dropped by `_qrad_from_table`; `score_binning` itself has
  **no penalty**, the optimizer multiplies by `1 + 0.75·n_empty`. An empty leaf can always be removed
  (collapse the parent) without changing the mask of the remaining sub-bins ⇒ the *penalized* optimum is
  empty-free. Position-independent.
* **2^(−τ/0.35) Planck↔Rosseland blend** — depends only on `ku_rosseland`/`p`, i.e. on the mask. No
  position dependence (no τ-edge value enters `tau_i`; the *physical* τ of Eq. 12 is the recovered
  `κ_ros·p/2.74e4`, not the tree edge).
* **Per-leaf sorted curves** — the only genuine carrier of cut-position information into the mask: leaf
  τ-*lo* edges change `i_bot`. The upper edges only change `i_top`, which is unused.

### 1.3 Piecewise constancy and canonicalization (A1, explicit)

For one cut with all others fixed, the mask changes only when the cut crosses a boundary of
* membership (`y` values for τ cuts, `x` values for λ cuts), or
* the `i_bot` step function (τ cuts only: boundaries at `at = −log10 τ_Ros[k]`, k = 0..nlev−1).

Because every sub-bin's τ coordinate **is** `−log10 τ_Ros[k]` for an integer k, the union of the two
boundary sets on the τ axis is just the set of in-window level thresholds. Measured:

| model | in-window level thresholds | of which are sub-bin τ coords | extra | merged | canonical τ positions (min-gap) |
|---|---|---|---|---|---|
| g05 | 92 | 91 | **1** (`5.056695`) | 92 | 90 |
| g06 | 90 | 87 | **3** (`4.268978`, `4.791554`, `5.080898`) | 88 | 88 |
| G2_1D | 90 | 89 | **1** (`5.275700`) | 90 | 88 |

So: **yes, cut positions can be canonicalized to the gap between consecutive distinct sub-bin
coordinates** — exactly for the λ axis; for the τ axis the canonical gap set is the *level* grid, i.e.
the distinct sub-bin τ coordinates **plus at most 3 extra levels per model**. Even at those extra levels the
mask often stays the same: for g05, moving a cut across `5.056695` changes `i_bot` (24 ↔ 23) and the
descriptor, but the resulting **band mask and rms are byte-identical** (mask `74d2e20d77`,
rms 9.012259e8, `A_demo2.json`). Empirically: 40 positions inside one g05 τ class → 1 distinct
partition and 1 distinct rms (E3); snapping every cut of the 5 known trees to its class midpoint →
identical partitions and identical rms (E2); the whole 90-position root sweep gives 89 distinct scores for
90 classes (E4).

### 1.4 One-cut-complete sweep on the frozen root (E4)

Sweeping the root τ cut of the staged g05 winner over **all 90 canonical positions** (rest of the tree
fixed): best = the current position (τ = 1.8692, rms 4.899371e7); next 1.5471 → 5.2297e7; the g06 root value
4.37 → 1.6644e8. Two consequences: (i) the position polish *cannot* be blamed for missing a better root
position at this topology — 1.87 is the global optimum of that 1-D sweep; (ii) a "certificate" of this kind
is cheap (90 evals ≈ 35 s) and should be part of any completeness claim.

### 1.5 Where the current search cannot reach (structure of the polish)

* `_tree_position_search` / `_refine_node` try only `at ± {0.10, 0.05, 0.02}` and adopt only strict
  improvements ⇒ they are **plateau-blind**: an improvement behind a plateau wider than the step is
  invisible (a 0.1 step that lands in the same class yields an identical cost and is therefore *not*
  taken).
* Measured class widths (g05): τ: 91 classes, median 0.0777, max 0.1627, **8 classes wider than the 0.10
  step**; λ: 2630 classes, median 7.6e−4 ⇒ a single 0.02 step jumps **≈ 26 λ classes**, and the polish only
  ever probes 4 candidate positions (0.10/0.05/0.02) out of 2434 permissible ones.
* The staged path additionally *freezes* the top τ cut (`freeze_tau_cuts(top_only=True)`): it is skipped by
  `_tree_position_search`, `_refine_node`, `_iter_removable_with_path` (so no SPLIT/TRANSPLANT/REALLOC can
  move or remove it). At fixed staged topology this freeze is harmless (E4), but it does prevent the
  topology search from ever restructuring the top region (e.g. turning the top into a λ-split region).

### 1.6 Where the score actually lives (for the parent's plan)

Bands are independent in the RTE, so `q(z) = Σ_b q_b(z)` and the residual is the rms of a sum — the
objective is **not** decomposable over leaves/groups (no leaf-wise bound ⇒ no DP/branch-and-bound over
partitions), but it **is** decomposable over *bands*: one can cache the per-band triple
(`κ_planck[:,:,b]`, `κ_ross[:,:,b]`, `B_band[:,b]`), which depends **only on the band's member set** (the
tables are mask-only, `calculate_tau_bin_opacities` never sees layer indices), then a candidate's score is
`rms(Σ_b Q(κ_b, B_b) − q_full)` with `Q(κ_b, B_b)` itself cacheable per distinct band (measured RTE cost
per band: **1.5 ms**).

---

## 2. Sub-bin coordinates (per model)

Source: `inv["bin_x_all"] = log10(λ_center·1e8)`, `inv["bin_y_all"] = −log10 τ_Ros(τ_λ=1)`
(`qrad_core.precompute`, L388–391); the τ edge grid of the descriptor step function is
`−log10 τ_Ros[level]` from `inv["tau_ross"]`.

| quantity | g05 | g06 | G2_1D |
|---|---|---|---|
| sub-bins (nbins·nsubbins) | 3936 | 3936 | 3936 |
| distinct λ coords (all) | 3936 | 3936 | 3936 |
| distinct τ coords (all) | 92 | 88 | 89 |
| in-window sub-bins | **2631** | **2631** | **2671** |
| distinct λ in window | 2631 | 2631 | 2671 |
| distinct τ in window | 91 | 87 | 89 |
| τ_Ros levels (atmosphere) | 150 | 150 | 500 |
| level thresholds in window | 92 | 90 | 90 |
| → canonical τ classes/gaps | 91 gaps / **90** min-gap positions | 89 / 88 | 91 / 88 |
| λ classes/gaps | 2630 gaps / **2434** min-gap positions | 2630 / 2433 | 2670 / 2463 |
| λ spacing (in-window, Δlog10λ) | min 9.7e−5, p10 3.1e−4, **median 7.6e−4**, p90 1.2e−3, max 2.8e−3 | ≈ same | min 9.7e−5, median 7.5e−4, max 2.0e−3 |
| τ spacing (in-window, Δ(−log10τ)) | min 0.065, p10 0.069, **median 0.078**, p90 0.100, max 0.163 | 0.066/0.081/0.120/0.165 | 0.059/0.074/0.126/**0.239** |
| `clamped_top` (τ-law of the top leaf) | −0.6162 | — | −0.6347 |
| excluded by the window | 1305 = 1265 (λ<1000 Å) + 40 (y≥7, λ≥1000 Å) | 1305 | 1265 |

Quantization: the λ axis is *not* quantized in a useful way (all 3936 sub-bin centers distinct, within-bin
spacing ~1e−4…1e−3); the τ axis is **hard-quantized** to the atmosphere's τ_Ros level values (92 distinct
for 3936 sub-bins, i.e. ~43 sub-bins share each τ value) — this is what makes τ cuts canonicalizable to
~90 positions. Note the window clamp `clamped_top` (L510) *replaces* the top window edge in the
descriptor, so the top leaf's `i_bot` is a fixed constant, not a function of any cut.
(*g06's `clamped_top` was not dumped separately; its in-window threshold count is 90.)

Caveat (affects any "global minimum" statement): **1305 of 3936 sub-bins lie outside the window and are in
no band at all** (they still contribute to `q_full`, the residual baseline). The score, hence the
"minimum", is defined relative to that fixed window; widening λ below 1000 Å would change the problem.

---

## 3. Exact space counts

### 3.1 Tree shapes

Axis-labeled guillotine trees with exactly k leaves: Catalan(k−1) × 2^(k−1) —
k = 2: 2; 3: 8; 4: 40; 5: **224** (total 274 for 2..5 leaves). Each interior node picks its own axis, so
almost all of the space is in the *position* choices, not the topology.

### 3.2 Canonical placement counts (g05, exact where feasible)

`A_counts.py` counts placements as: strictly increasing canonical positions in the window, pairwise
≥ min-gap, every leaf non-empty (min-gap and non-empty enforced by DP).

| family | 2 leaves | 3 | 4 | 5 |
|---|---|---|---|---|
| τ-only (score classes; score-relevant) | 90 | 3 880 | 106 708 | **2 103 525** |
| τ-only (data classes only; pure partitions) | 89 | 3 796 | 103 333 | 2 017 157 |
| τ-only pure data-gap partitions (no min-gap) | 90 | 4 005 | 117 480 | 2 555 190 |
| λ-only (score classes) | 2 434 | 2 619 494 | 1.6458e9 | **6.7126e11** |

Product-formula counts, per leaf count (Σ over labeled shapes of the product of the canonical choice
counts, using the *global* position sets — an upper bound, since nested rectangles have fewer classes):
k=2: 5 048, k=3: 5.10e7, k=4: 6.43e11, k=5: **9.09e15** for all shapes; the *staged* family (root τ +
λ + per-column τ stack, 5 leaves) has ≈ 90 · 2434 · 2 · C(90,2) ≈ **1.8e9** placements, of which the
current coarse scan (`scan_bottom_fine_grid`, dlam = 0.1, dtau = 0.2) evaluates ≈ 270 (~1.5e−7).

g06 / G2_1D are the same order (τ-only 5-leaf: 1 934 239 / 1 857 939; λ-only 5-leaf: 6.701e11 / 7.074e11).

### 3.3 Cost of enumeration (0.34 s/eval measured)

| target | placements | naïve wall clock (single core) |
|---|---|---|
| canonical single-cut certificate, g05 staged winner (3τ+1λ) | 2 704 evals | **0.3 h** |
| canonical single-cut certificate, generic 2τ+2λ tree | 5 048 evals | 0.6 h |
| τ-only cap-5 family | 2.10e6 | **8.3 days** |
| staged family (root τ + λ + 2τ stack) | ≈ 1.8e9 | ≈ 19 000 years |
| λ-only cap-5 family | 6.71e11 | ≈ 7 200 years |
| all shapes, product bound | 9.1e15 | ≈ 1e8 years |

But the per-eval cost is dominated by a **candidate-independent** step: `calculate_tau_bin_opacities`
permutes the sub-major kappa table (`K[order]`, 480 MB) once per call — measured **0.336 s for a
*one-band* call** (all 2631 points in one band) vs 0.345 s for the full 15-band score, with the RTE at
1.5 ms/band. With the band decomposition of §1.6 the τ-only family collapses to
≈ 3 bands × #τ-intervals (C(91,2) ≈ 4.2e3 intervals) ≈ **1.3e4 band-table builds + 1.3e4 band RTE solves
(20 s) + 2.1e6 compositions** (each: sum 15 cached 150-vectors + rms ≈ µs), i.e. **≈ 1–2 h single core**
instead of 8.3 days. This is the only route I see to an exact certificate at 5 leaves.

### 3.4 Reductions (A4)

* **Empty-leaf pruning**: penalty-free optimum is empty-free; forces every leaf to contain ≥1 sub-bin
  (already applied above: it removes 2.555e6 → 2.104e6, i.e. ~18% of τ-only placements).
* **Coordinate clustering**: the τ axis is already clustered to 91 classes (43 sub-bins/class); the λ axis
  can be clustered at three natural granularities: sub-bin (2630 gaps), ODF bin (328 gaps → λ-only 5-leaf
  ≈ C(327,4) ≈ 4.6e8), or a uniform coarse grid (e.g. 21 positions at Δlog10λ = 0.1 → C(20,4) = 4845).
  Clustering is what makes any family enumerable, at the price of exactness (only the τ-only family is
  exactly enumerable at full resolution).
* **Symmetry**: band permutation does not change the score (bands are independent in the RTE), so each
  partition is counted once as a mask, not once per leaf ordering; leaf *order* does matter for the
  `group → 3 bands` factorization, so the count above is over ordered DFS tilings (the mask is not
  quotiented by anything else).

---

## 4. What "global minimum" can mean here (precise semantics + verdict)

The searchable object ("decision variable") is a guillotine tree = (topology, axis labels, cut
positions). Given §1–§3, there are exactly four levels of guarantee one can state; nothing weaker is
worth calling a guarantee and nothing stronger is affordable:

* **C0 — canonical coordinate-wise optimum (achievable, cheap).** "No single cut movement to *any* of the
  canonical positions improves the penalized cost." Certificate cost = Σ over cuts of the canonical class
  counts (each cut's count ≤ the full-window one, since its span is smaller). For the 5-leaf g05 staged
  winner: 3 τ cuts · 90 + 1 λ cut · 2434 = **2704 evals ≈ 0.3 h**; a generic 2τ+2λ tree: 5048 evals
  ≈ 0.6 h. With a full re-polish per better move and 2–3 Gauss–Seidel rounds, still ≲ 2 h. This is exactly
  the guarantee the current ±0.1/0.05/0.02 polish *does not* provide (it probes 4 of 2434 λ positions and
  is plateau-blind).
* **C1 — exact optimum of the τ-only cap-5 family (achievable).** Enumerate all 2 103 525 canonical
  5-leaf τ partitions (equivalently the 2 555 190 pure data-gap partitions, then canonically place the
  edges) using the band decomposition: ~1.3e4 cached band builds + ~2e6 cheap compositions ≈ **1–2 h**;
  memory for the cache is small (each band table ≈ 300·150·2 floats ≈ 0.7 MB ⇒ ≤ 10 GB at 1.3e4 bands —
  store per-band Q vectors (150 floats) instead: 1.3e4·3·150·8 B ≈ 47 MB). Caveat: this is a *sub-family*
  (no λ cuts); the g06 winner is not in it, so its optimum is a lower bound for the full problem, not the
  cap-5 global minimum.
* **C2 — exact optimum over the full 2-D cap-5 space: infeasible.** ≥ 6.7e11 placements (λ-only family
  alone), ≈ 7 200 core-years naïve; the all-shape product bound is 9.1e15. There is **no** substitution by
  DP/branch-and-bound: the objective is not additive over leaves (rms of a sum of band profiles), and no
  nontrivial optimistic bound on a rectangle's contribution exists (a leaf's contribution depends on the
  *other* bands through the rms). The only honest 2-D certificates are move-set restricted (C0) or
  grid-restricted ("global optimum over all trees with cuts on grid G"), where the count is made small by
  construction: e.g. Δlog10λ = 0.1 × Δ(−log10τ) = 0.2 with 21 × 35 grid points gives ≈ Σ_shapes(56)^(k−1)
  = 1.0e7 placements ≈ 40 days naïve — still too slow at full resolution, so a certified 2-D guarantee
  needs the band decomposition *plus* a coarsened λ grid or a much faster evaluator.
* **C3 — probabilistic/portfolio claims**: "best of K seeds/beam members" — explicitly *not* a guarantee
  (the g05 evidence shows two byte-identical campaign winners and a 1.66× better basin reachable only by
  warm start), but it is the only thing the current code produces.

**Verdict.** With the present evaluator (0.34 s/eval), the strongest *affordable* statements are C0 (any
leaf count, ≲ 2 h per tree) and C1 (τ-only cap-5, exact, ≈ 1–2 h with a modest caching refactor); C2 is
impossible, in the information-theoretic sense that even the reduced candidate set is ≳ 1e11 placements and
no compositional bounding applies. A *complete* cap-5 guarantee over the full 2-D space would require either
(a) accepting a coarse cut grid (e.g. 21 λ × 35 τ positions) and doing C2 on it — needs the band
decomposition to bring per-candidate cost from 0.34 s to ≲ 30 µs, and then ~1e7 candidates ≈ 5 min, which
is *feasible but no longer exact* w.r.t. the full-resolution space, or (b) a different objective
decomposition that does not exist for this metric.

### 4.1 Immediate practical consequences for the g05/g06 issue

1. The blocker is **not** the frozen root position (E4: 1.87 is optimal at that topology) — it is the
   *topology/allocation* (λ structure + per-column τ depth). Any plan should target structural moves
   (λ split location, deep/free vs stacked allocation), not more root polishing.
2. The polish budget should be re-aimed at **canonical sweeps** instead of ±0.1/0.05/0.02 steps: a λ cut
   has 2434 score-relevant positions; the current polish can only ever see 4 of them per sweep.
3. The correct "certificate" to report next to any winner is C0 at the winner's topology (≈ 0.6 h for
   5 leaves), which would upgrade the search's claim from "local fixed point of ±0.1 moves" to "no single
   canonical cut move improves". Adding C1 gives "and it beats every λ-free cap-5 binning" — a genuinely
   reportable, falsifiable completeness statement.
4. Empty-band penalty and `min_opacity_delta = 1.0` can be ignored in any completeness argument (both are
   mask-level / inert at defaults); `n ≤ 10` groups collapse to a single band and are mask-level too.

### 4.2 Honesty / limitations of this study

* Absolute eval cost is machine- and load-dependent (0.34 s warm/quiet vs ~2.5 s in the campaign logs);
  the wall-clock estimates scale linearly with it.
* The band-cache speed-ups in §1.6/§4 are *measured ingredients* (mask-only tables; exact band additivity
  `q = Σ q_per_band`; 1.5 ms/band RTE; 0.336 s for a 1-band `calculate_tau_bin_opacities`), but the
  cached enumerator itself was not implemented here (≈ 1–2 h of engineering + run time); the counts in §3
  are exact regardless.
* `thr ∖ y` extra thresholds and the `i_bot`-only dependence were established for the three models at the
  standard window; other windows/models need the same one-off check (cheap: `A_counts.py` + `A_demo2.py`).
