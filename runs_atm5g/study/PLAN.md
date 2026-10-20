# Convergence plan for the cap-5 binning search (g05/g06 study, 2026-10-18)

Synthesized from three parallel studies (A structure, B algorithms, C empirical) run on
`mean_atmosphere_group_05`/`_06` after the campaign found that g06's tiling beats g05's own
optimum by 40% (4.899e7 vs 2.9476e7 on g05). Reports in this directory:
`A_structure.md`, `B_algorithms.md`, `C_empirical.md` (with scripts/artifacts).

## Verdict up front

- **True global optimality over all ≤5-leaf guillotine tilings is infeasible**, with numbers:
  canonical space ≈ 10¹²–10¹⁶ tilings; no admissible pruning bounds exist (non-monotonicity
  measured: refining a winner can worsen the rms); guillotine DP is blocked because the objective
  couples all leaves through the global RTE. Even completeness at campaign resolution
  (34 τ × 14 λ candidate cuts) is 12.7M trees / >2.5M partitions ≈ ≥10.5 days single-process.
- **Achievable ladder** (each with an explicit, machine-checkable scope):
  - **L0 — no root-τ basin excluded**: root-τ-complete staging — all ~93 canonical root cuts ×
    the fine-grid + refine, root freed. 14–16k evals ≈ 1.2–2.2 h per atmosphere. This makes the
    g05 failure class impossible by construction (the winning g06-shaped basin sits under a
    different root).
  - **L1 — exact optimum inside a stated family**: exhaustive enumerate + score over a curated
    candidate-coordinate set (minutes; measured: 1423 partitions ≈ 9 min; scaling ×1.7 per extra
    τ value, ×3.4 per extra λ value). The family must always be written down with the result.
  - **L2 — certified local optimality**: complete canonical 1-cut sweeps (2.7–5k evals ≈ 15–30 min)
    → `certificate.json`; optional complete pairwise τ×τ sweep (~8.5k evals ≈ 1 h); τ×λ ≈ 29 h;
    λ×λ infeasible. The existing ±0.1/0.05/0.02 polish is plateau-blind (probes ~4 of ~2400 λ
    positions) and provides none of this.
  - **Never subsample**: the rms surface is sharply peaked — only 4–5 of 1276 partitions land
    within 5% of the best. Use complete mini-exhaustives, not samples.

## Evidence (one line per study)

- **A (structure).** rms = F(final band mask) exactly; cut positions collapse to canonical classes
  (verified: snapping trees to class midpoints gives bit-identical rms). g05: 90 τ / 2434 λ classes;
  only 2631 of 3936 sub-bins are in-window. 274 labeled guillotine shapes for ≤5 leaves
  (2/8/40/224). Placements: τ-only 2.1e6 (exactly solvable in 1–2 h via band decomposition —
  band tables are RTE-independent); λ-only 6.7e11; all-shape bound 9.1e15. The frozen root was
  **not** the blocker on g05: a complete root sweep shows τ=1.869 is optimal within that shape;
  the better basin needs a leaf-budget/allocation change across roots.
- **B (algorithms).** 0.32–0.43 s/eval (95% band averaging; RTE 0.4%; the "~3 s" code comment is
  stale). 92 in-window τ coordinates → 93 canonical root cuts. The move repertoire cannot cross
  basins (`--no-freeze-top` returns the identical tree): position steps ≤0.10, fixed split
  offsets, column-local TRANSPLANT. Ranked portfolio with costs; implementation sketch below.
- **C (empirical).** Complete mini-exhaustive over τ* = {0.35, 0.9, 0.95, 1.87, 2.1, 4.07, 4.37}
  × λ* = {3.82}: 1423 partitions (1276 distinct), all scored on g05 and g06 (~9 min each).
  Best on g05 = 2.947555e7 = the warm-started incumbent, **rank 1** (runner-up +0.011%, next
  structure +10%); best on g06 = 3.621974e7, rank 1 (runner-up +0.12%). Complete 1-cut
  neighborhoods over all 44 τ / 14 λ campaign cut values: **0 improvements** (99/101 moves).
  So the current incumbents are exactly optimal at campaign-candidate resolution; the staged g05
  winner was search-limited (66% above optimum), the cross-seeded/warm-started ones are not.

## Implementation plan (proposals only — nothing coded yet)

`qrad_optimize.py`:

1. Helpers: `canonical_coords(model)`; exact `partition_signature(tree)` (hashable induced mask,
   doubles as memo key); `root_tau_branches()`; `complete_1d_sweeps(tree)` + certificate output;
   `enumerate_family(coords)` + `MemoEvaluator` (measured ~50% memo hit rate).
2. Flags: `--root-complete` (loop right after the staged-seeding block; per-branch budget;
   `freeze_top` forced off), `--certify` (1-cut; optional `--certify-2d tau|lambda`),
   `--coords-from <json|auto>` (family definition), `--memo`. Every result prints a
   **coverage/scope report** stating what was and was not searched.
3. Optional per-leaf band-table cache (~2.5× on sweeps).
4. Roll-out: (a) certificates on the current winners (~15–30 min each) → per-atmosphere "no
   1-cut improvement" claim; (b) root-complete rerun of all 12 atmospheres (~1–2 h each, serial
   overnight) → L0 claim; (c) L1 family runs around each winner; (d) matrix/paper text annotates
   each number with its scope; true global is documented as intractable (space ≥10¹², no
   admissible bounds).
5. Fold **cross-atmosphere warm starts** into the seed portfolio (matrix-guided: best foreign
   column entry) — already demonstrated as a cheap basin hop (see below).

## Open methodological choice

Scoring window: campaign numbers use the CLI default log₁₀τ ∈ (−5,3); the full window (−0.63,7)
shifts values by a few % and slightly swaps basin rankings (B §1). Decide and standardize one
for the paper.

## Cross-seed pass context (running while the studies were done)

`trees/atm5g/<atm>_s2.json` (warm start = best foreign of each matrix column; uncapped refine):

| atm | seed rms | refined rms | note |
|---|---|---|---|
| G2_1D | 5.3273e7 | 5.0786e7 | native best 4.315e7 keeps |
| K4_p05 | 1.0206e8 | **2.9589e7** | new best (was 3.112e7) |
| g01 | 5.1500e7 | **4.7738e7** | was 5.15e7 |
| g02 | 4.5858e7 | **4.5858e7** | at/just below native |
| g03 | 4.1901e7 | **4.1163e7** | ~native |
| g04 | 4.9081e7 | **4.6496e7** | ~native |
| g05 | 2.9479e7 | **2.9476e7** | the original defect case |
| g06 | 6.9010e7 | 6.8387e7 | native 3.622e7 keeps |
| g07 | 1.0224e8 | **8.7121e7** | was 9.3e7 |
| g08 | 1.5659e8 | **1.4808e8** | was 1.65e8 |
| g09, g10 | — | (running) | rebuild + `matrix.pdf` refresh after |
