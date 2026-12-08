# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Tau-sorting is an opacity binning tool for stellar atmosphere radiative transfer. It reads opacity distribution functions (ODFs), continuum opacities, and a 1D atmospheric model, then sorts opacity sub-bins into tau-groups and calculates band-averaged (Planck/Rosseland mean) opacities. The Python implementation (`tausort.py`) is a port/evolution of the original C code (`tausort.c`).

Key physics reference: **Vögler, Bruls & Schüssler (2004), A&A 421, 741–754** — the opacity-binning method (building on Nordlund 1982; Ludwig), DOI [10.1051/0004-6361:20047043](https://doi.org/10.1051/0004-6361:20047043). Full HTML: [aa0043.right.html](https://www.aanda.org/articles/aa/full/2004/26/aa0043/aa0043.right.html); PDF: [aa0043.pdf](https://www.aanda.org/articles/aa/pdf/2004/26/aa0043.pdf). Equations 6, 11, 12 (Planck↔Rosseland blend), 16, 17 are implemented here. The threshold 0.35 (τ₀ in Eq. 12) switches between Planck and Rosseland mean (per `insturctions.md`). The local copy of the HTML full text is `papers/voegler_bruls_schuessler_2004_aa421_741_full.html`; note `papers/Simulations-of-magneto-convection-in-the-solar-photosphere.pdf` is the companion MURaM code paper (Vögler et al. 2005, A&A 429, 335), not this one.

## Commands

```bash
# Run the main tau-sorting tool (`main` subcommand is required)
uv run python tausort.py main
uv run python tausort.py main --help     # see all CLI options
# set tau-group edges (repeat the flag per edge; use = so negatives aren't parsed as flags):
uv run python tausort.py main --tau-bin-edges=-0.63 --tau-bin-edges=7.0
# split-lambda mode: shared tau binning + a per-tau-group 0/1 flag string (one digit per
# tau group) picking which groups subdivide into the lambda cells. Here 8 tau groups,
# lambda cut at 3.8, split only groups 2-5. (All three input modes seed the same
# guillotine-tree IR; see "Outputs" below.)
uv run python tausort.py main --lambda-bin-edges 3 --lambda-bin-edges 3.8 --lambda-bin-edges 5 \
    --split-lambda 00111100
# Q_rad-driven binning optimizer: minimize the rms residual directly. Beam search is the
# default (beam_width>=2); --beam-width 1 is the greedy grow (one midpoint split per round).
# The former --method cd|nm and its separate greedy optimizer paths are gone -- beam_width is
# the only structural knob; position refinement is always coordinate-descent.
uv run python qrad_optimize.py --model G2_1D.dat --max-seconds 600 --save-plot opt.png
# general-2D guillotine tree search, writes the optimized kappa table:
uv run python qrad_optimize.py --beam-width 3 --save-dat
# render a tau-lambda binning plot for every improved binning the search finds:
uv run python qrad_optimize.py --beam-width 3 --max-seconds 600 --plot plots
# opacity segments per group (default 3 = low/mid/high; 1 = no opacity split) and the
# boundary rule / rank of the split ablation:
uv run python qrad_optimize.py --n-splits 1 --max-groups 15
uv run python qrad_optimize.py --split-mode equal_count --rank-mode raw_kappa
# the (groups x opacity-splits) trade at equal band budget (A2 artifacts):
uv run python runs_atm5g/bandsplit/run_band_budget.py --stage rescored
uv run python runs_atm5g/bandsplit/run_band_budget.py --stage optimized --seed 0 --jobs 2
# root-complete staging (A3): enumerate the canonical root tau cut instead of freezing it.
# Every canonical root position becomes a branch seed; inside the branch the staged
# allocation grid -> polish -> topology -> polish runs with the root never frozen.
uv run python qrad_optimize.py --model mean_atmosphere_group_05.dat --root-complete \
    --root-branch-evals 400 --root-alloc grid
# the same phase through the driver (one atmosphere per process, results written
# incrementally; --position-min/--position-max scope the enumeration to a range and
# --position-stride/--position-offset shard one atmosphere over several processes):
uv run python runs_atm5g/rootcomplete/run_root_complete.py --model G2_1D.dat --branch-evals 400
uv run python runs_atm5g/rootcomplete/collect_root_complete.py   # artifacts: root_complete.{json,md}

# Run tests
uv run python -m unittest test_kappa_band_reader.py
uv run python -m unittest test_plot_kap_mean_grid.py
uv run python -m unittest test_build_split_band_index.py   # split-resolved band index
uv run python -m unittest test_kappa_dat_export.py         # parametrized .dat export
uv run python test_derivatives.py        # quick script, not unittest-based

# Compile the C version (reference implementation)
make            # builds tausort.x
make clean

# Install dependencies
uv sync

# Convert inputs to the fast .npy caches that `main` reads (positional INPUT [OUTPUT])
uv run python tausort.py convert-odf ODF_nc_format.nc ODF_format.npy        # (or convert_odf_to_npy.py -i/-o)
uv run python tausort.py convert-continuum continuumabs.dat continuumabs.npy

# Run the Q_rad explorer web app as a managed background server (uses ./.venv)
uv sync                 # create ./.venv + install deps (once)
make start              # start webapp/server.py detached -> http://localhost:8771
make status             # running?    (PID in .webapp.pid, logs in webapp.log)
make stop               # stop it
make restart            # stop + start

# Deploy the Q_rad webapp (both scripts are re-run safe: build/ship, up -d, verify)
./deploy-to-1blu.sh    # 1blu VPS (https://tausorting.mihac.de): local amd64 build, streamed over SSH, compose up -d
./deploy-to-oracle.sh  # oraclearm3, /home/ubuntu/docker/tau, https://tau.filetki.de: rsync ./ -> src/, remote `docker compose up -d --build tau`; the big inputs (ODF_format.npy, continuumabs.dat/.npy, data/) live in the tau dir root and mount as /data:ro via TAUSORT_DATA_DIR=/data; mem_limit is 8g — do not lower it (OOM-loops the precompute)
# Lint + format (pre-commit hook runs these on `git commit`; see "Pre-commit" below)
uv run ruff check .               # lint only (autofix: --fix)
uv run ruff format --check .      # whole-tree format check
uv run darker --formatter=ruff .  # diff-only format: touches changed lines since HEAD only
```

Native git workflow: `uv run pre-commit install` wires `.pre-commit-config.yaml`
into `.git/hooks/pre-commit` (already installed in this checkout). Hooks are scoped
to Python files (`ruff-check --fix`, **darker** with the ruff backend — diff-only
formatting of lines changed since HEAD, so commits never bulk-reformat untouched
code — trailing whitespace, end-of-file fixer) plus repo-wide `check-yaml` /
`check-added-large-files` / `check-merge-conflict` — C sources, model atmospheres,
and paper vendor files are excluded (mixed line endings).

Ruff is configured in `pyproject.toml` under `[tool.ruff]` — line length 120,
target `py312`, rules `E,F,W,I,UP` with a small ignore list (`E501`, `E741`,
`UP007`).

## Architecture

- **`tausort.py`** — Main entry point. Typer CLI app that orchestrates the full pipeline: read inputs, compute reference opacities (Rosseland mean), interpolate onto the atmospheric grid, assign sub-bins to groups, split each group into opacity segments, compute band-averaged opacities, and write outputs (see "Outputs" below). Contains dataclasses `AtmosphericData`, `ODFData`, `ContinuumData`. The single grouping IR is a **guillotine tree** that recursively cuts the (−log10 τ, log10 λ) plane along `tau` or `lam`; its leaves are the `(τ, λ)` groups. `_iter_leaf_rects` enumerates leaves in τ-major DFS pre-order; `build_group_specs_tree` builds the per-group descriptor (`group_tau_edges` / `group_lam_edges`) every downstream stage consumes; `assign_tree` vectorizes sub-bin → leaf membership (the τ window is open-ended for membership — `extend_tau_window=True` puts sub-bins deeper/shallower than `window_tau` into the edge leaves, as in `tausort.c`; only the λ window still drops sub-bins); `_resolve_grouping_inputs` turns the CLI options (`--split-lambda` / `--lambda-per-tau` / uniform) into the per-tau-group λ-edge list (`lpt`) that `qrad_optimize.tree_from_lpt` lifts to a tree (τ cuts at the root, a λ-chain per band). `main()` routes **every** mode through this tree — the 7 legacy grouping helpers (`assign_tau_to_bin` / `assign_split_lambda` / `assign_per_tau_lambda` + `build_group_specs_per_cell` / `_split_lambda` / `_per_tau`) and the `optimize_tau_bin_edges` high-overlap proxy are **deleted**. Also: `sort_weighted_opacity_per_tau_bin` (per-group sorted κ·Δλ·B curves), `build_split_band_index` (group → low/mid/high splits → combined band index), `calculate_tau_bin_opacities` (Planck/Rosseland means + 0.35 transition merge).
- **`planck.py`** — Planck function B_lambda(T) and its temperature derivative (both numerical and analytic). Used for Rosseland/Planck mean weighting.
- **`group_derivatives.py`** — Analysis/visualization of how opacity group boundaries affect results. Reads grouped column files and computes derivatives via spline fits.
- **`kappa_band_reader.py`** — Reads/writes the C-format binary (`kappa_*.dat`). `read_kappa_4_band_comparison` parses the 8-int header and reshapes the opacity arrays into a `KappaBandComparison`; `write_kappa_4_band_comparison` is its exact inverse and is what `tausort.py main` calls to emit the parametrized `.dat` (via `build_kappa_band_comparison`).
- **`plot_kap_mean_grid.py`** — Generates grid plots of band-averaged mean opacities.
- **`convert_odf_to_npy.py`** — Converts the large `.dat` opacity files to `.npy` format for faster loading.
- **`rte.py`** — Standalone 1D radiative-transfer solver: `Solver` (short-characteristics formal solution, returns intensity/`J`/`F` and a blended heating rate `get_Q`), `compute_tau`, `ParallelSolver`. Only depends on numpy + multiprocessing.
- **`compare_Qrad_from_kappa.py`** — Q_rad validation/analysis (the *analyze* half, now in-repo). Reads kappa tables via `read_kappa_4_band_comparison`, interpolates onto `models/G2_1D.dat`, solves the RTE with `rte.Solver`, and plots Q_rad vs the full-ODF reference (`Qrad_comparison.png`). Auto-discovers `kappa_*band_*.dat` in the repo root; `SELECT`/`LABELS` restrict the plotted cases. See README "Radiative-transfer Q_rad comparison".
- **`qrad_core.py`** — Shared Q_rad scoring core. The atmosphere is **selectable**: any validated 1D model under `models/` (default `G2_1D.dat`). `validate_model_file(path)` checks a file is a usable model — ASCII, 4 columns (z, ρ, p, T), ≥2 rows, and a **strictly decreasing** height column z (top first) — returning `{name, ok, error, n_rows, n_cols}` with a one-line reason on failure; `scan_models()` runs it over every file in `models/` and `valid_model_names()` returns the passing ones. Per-model **caches** (keyed by bare filename): `precompute(model)`/`_INV_CACHE` (reads the ODF, interpolates opacity onto that atmosphere, Rosseland τ, τ at τ_λ=1; the RTE gets it depth-from-top so `compute_tau` sees z increasing inward) and `reference(model)`/`_REF_CACHE` (full-ODF/gray baselines + log₁₀τ axis on that atmosphere; also reads an **optional** `data/kappa_goldenS.dat` "golden standard" into `q_golden` if present); `inv_for(model)` lazily precomputes on first use. Fills are guarded by `_CACHE_LOCK` (thread-safe). `_qrad_from_table(inv, …)` does the RTE solve → Q summed over bands. `score_binning(tau_edges, lambda_edges, flags, model=None, *, lambda_edges_per_tau=None, binning_tree=None, window=None, min_opacity_delta=1.0) -> dict` (`model` = which atmosphere; None → `DEFAULT_MODEL`) is the full binning→rms pipeline (assign → sort → split → band-average → RTE → residual). It is **tree-first**: precedence `binning_tree` (general-2D, any rectangular tiling) > `lambda_edges_per_tau` (per-τ-group λ) > shared-λ + `flags`; each is normalized to a guillotine tree via `qrad_optimize.tree_from_lpt` and consumed by `tausort.assign_tree` / `build_group_specs_tree` (the flat seed shims are retained for the manual-binning + compute/download surface). Both `webapp/server.py` and `qrad_optimize.py` import it; the webapp's `compute()` is a thin display wrapper over `score_binning`. `save_kappa_dat(..., model=None, *, binning_tree=None, lambda_edges_per_tau=None, ...)` runs the same pipeline but keeps the full opacity result, NaN-masks empty bands, and writes the C-format kappa `.dat` (via `tausort.build_kappa_band_comparison` / `write_kappa_4_band_comparison`) with a self-describing name.
- **`qrad_optimize.py`** — Q_rad-driven binning optimizer + Typer CLI. It **minimizes the Q_rad rms residual directly** via `qrad_core.score_binning` and is **tree-only** — every input (`binning_tree`, `lambda_edges_per_tau`, `tau_per_lambda`, `per_group_lambda`, or shared-tau + `flags`) is normalized to a guillotine tree (`tree_from_lpt` / `tree_from_columns`) and refined via one seed → grow → polish → topo path. **Grow** is a non-greedy **beam search** by default (`_beam_grow_tree`, `beam_width >= 2` (default 3): keeps rival topologies in parallel, tries several split positions per leaf, dedupes by leaf-rectangle signature `_tree_signature`), or greedy (`_grow_tree`, `beam_width == 1`: one midpoint split per round, committed immediately); **polish** sweeps every cut's position (`_block_fixed_point_tree` / `_tree_position_search` / `_refine_node`); **topo** (`_topology_search`: SPLIT/TRANSPLANT/REALLOC, each polished to its position optimum; count-neutral under `--max-groups` except SPLIT below the cap) runs independently of grow — `--topo/--no-topo` (default follows `--grow`), so `--no-grow --topo` restructures without beam growth. **root release** (`release_root_cut` / `_release_root_scan`) is the final phase: the staged pipeline freezes the shallowest tau cut for the bottom-region scan, and the release unfreezes it, sweeps it over +-1 in 0.1 steps (feasibility-guarded) and re-polishes, with its own fixed allowance `--release-root-evals` (default 80) on top of `--max-evals`; `--no-release-root` disables it. **root-complete staging** (`root_complete_search`, `--root-complete/--no-root-complete`) is the alternative to the frozen root: it enumerates the **canonical** root tau cut of the atmosphere — the gap midpoints of the union of the in-window sub-bin tau coordinates and the Rosseland-level thresholds, because the score is piecewise constant in the cut position (`canonical_axis_positions` / `canonical_tau_positions`) — and runs one branch per position, each with the root never frozen (allocation grid → polish → topo → polish, `--root-branch-evals` per branch, `--root-max-branches` to cap the branches, `--root-alloc grid|beam|both` to pick the branch's allocation step). Every run returns a **coverage report** (`result["coverage"]`: canonical positions, branches tried/skipped and why, distinct partitions evaluated, eval budget, per-branch rms distribution) — without it a good run is indistinguishable from a lucky one. The distinct partitions are counted with the **exact** signature `partition_signature` (the sub-bin → leaf assignment relabelled by first occurrence, byte-encoded); `_tree_signature` (3-decimal rounding) is kept for logging only. The `flags` / `per_group_lambda` / `lambda_edges_per_tau` arguments survive only as **seed shims** (they no longer drive separate optimizer modes), the inert `opt_tau`/`opt_lambda`/`opt_flags`/`tree` params, the `n_staged_seeds` portfolio (early selection picked dead basins), and the exhaustive `--grid-search` are removed path. Guardrails: `_valid_monotone` + per-axis min-gap + a multiplicative empty-band penalty (`make_evaluator`). `optimize_qrad(...)` is the public API (with `on_eval`/`on_progress`/`on_improve`/`should_stop` hooks for live progress, per-improvement tiling snapshots, and graceful abort); `score_fn` is dependency-injected so `test_qrad_optimize.py` tests the search logic with no ODF. Run-and-wait (~0.35 s/eval — that cost is 95% band averaging over the ODF sub-bins and 2% transfer solve, and it grows with concurrent searches; measured in `runs_atm5g/costmodel/`), bounded by `--max-evals`/`--max-seconds`; `--model <file>` picks which validated atmosphere under `models/` to optimize on (default `G2_1D.dat`). CLI grow/topology knobs: `--beam-width` (1 = greedy, >= 2 = beam, default 3), `--topo/--no-topo` (default follows `--grow`), `--release-root/--no-release-root` + `--release-root-evals`, `--beam-leaves`/`--beam-positions`, `--max-groups`, `--plot DIR` (render the tau-lambda tiling of every improved binning found during the search). The webapp exposes it as a background job (`POST /api/optimize_qrad` + `/api/optimize_qrad_status` polling + `/api/optimize_qrad_cancel`), surfaced as the "Optimize for Q_rad" button (it runs on the dropdown's selected model; the result is always a general-2D guillotine tree). The backend has `GET /api/models` (the Refresh button's re-scan) and includes the model list in `GET /api/init`; every compute/optimize/download request carries the chosen `model` and is rejected (400) if it fails validation. `--save-dat` writes the optimized binning's kappa table (via `qrad_core.save_kappa_dat`); the webapp exposes the same as a **download** (`POST /api/kappa_dat` streams the current binning's `.dat`, "Download kappa table" button).
- **`models/`** — holds the 1D model atmospheres (ASCII: `z[cm] ρ p T`, top-of-atmosphere first / z descending). `models/G2_1D.dat` is the tracked default and ships with the repo; drop additional models here and they become selectable in the webapp once they pass validation (`qrad_core.validate_model_file`: 4 columns, ≥2 rows, strictly decreasing z). Any validated model is the atmosphere the binning **and** the RTE run on (`score_binning(..., model=...)`); the webapp's **Model atmosphere** dropdown + **Refresh** button list them and report what's wrong with any file that fails. `models/G2_1D.dat` is the `--atm` default for `tausort.py main`; `compare_Qrad_from_kappa.py` runs on it. (The former per-star STAGGER models were removed.)
- **`tausort.c` / `global_tau.h`** — Original C reference implementation. The `diff_binning/` directory has alternative `global_tau.h` configs for different bin counts.

## Data Files (mostly not in git, see .gitignore)

`.dat`/`.npy`/`.nc` are gitignored **except** `models/G2_1D.dat` (un-ignored via `!models/*.dat`, so it ships with the repo). The main inputs:
- `models/G2_1D.dat` — the tracked default 1D atmospheric model (ASCII: height/density/pressure/temperature). Additional models dropped in `models/` are auto-detected + validated (selectable in the webapp).
- `ODF_nc_format.nc` — ODF data: shape `[nt=300, np=150, nbins=328, nsubbins=12]`, stored as short integers (float = 10^(ODF/1000))
- `continuumabs.dat` / `continuumscat.dat` / `continuumall.dat` — Continuum opacities on the same (T, p, nbins) grid

## Outputs (`tausort.py main`)

`main` resolves its CLI options (`--tau-bin-edges` / `--lambda-bin-edges` / `--split-lambda` /
`--lambda-per-tau` / `--tau-per-lambda`) into a **guillotine tree** (via `_resolve_grouping_inputs` →
`qrad_optimize.tree_from_lpt` / `tree_from_columns`), assigns each wavelength sub-bin to a **tree leaf** — a `(τ, λ)`
**group** (`assign_tree`) — then splits each group into `nSplits` opacity segments
(`--n-splits`, default 3 = low/mid/high, via `_segment_breaks_vectorized` → `build_split_band_index`).
The final band count is
`nBands = nSplits * nGroups`; the band axis factorizes as `band -> (group = band // nSplits,
split = band % nSplits)` and the leaves are numbered in DFS pre-order — τ-major for the τ-outer
modes (τ cuts at the root, a λ-chain per τ band), λ-major for columns mode (λ cuts at the root,
a τ-chain per column) — the canonical band order for **every** mode. Every mode produces
the same per-group **descriptor** — `group_tau_edges[nGroups, 2]` (-log10 τ lo/hi) and
`group_lam_edges[nGroups, 2]` (log10 λ/Å lo/hi) — which the shared downstream
(`sort_weighted_opacity_per_tau_bin`, `compute_bot_segment_overlap_per_tau_bin`, both plots,
the saver) consumes. The four input modes all seed this one tree:

- **Uniform** (`--lambda-bin-edges 3 5`, default): one λ window, `group == τ index`.
- **Split-flag (`--split-lambda 00111100`)**: shared τ binning + a per-τ-group 0/1 flag string;
  flagged groups subdivide into the λ cells, the rest span the whole window
  (`nBands = nSplits · Σ_k (split[k] ? nLambda : 1)`).
- **Per-tau-group λ (`--lambda-per-tau`)**: shared τ binning where each τ group carries its
  **own** λ edges (repeat the flag once per τ group; 2 edges = that group unsplit); all groups
  share the outer `[min,max]` window, the interior cut(s) vary. (This is the seed shape
  `qrad_optimize --per-group-lambda` produces.)
- **Columns (`--tau-per-lambda`)**: shared λ split where each λ column carries its **own**
  τ edges (repeat the flag once per λ column; independent τ counts allowed, T-junctions fine);
  all columns share the outer `[min,max]` τ window. Every bin stays a rectangle.

`--split-lambda`, `--lambda-per-tau`, and `--tau-per-lambda` are mutually exclusive.

Two files are written (both gitignored):

- **`tau_bin_opacities.npy`** (`save_tau_bin_opacities_npy`) — structured array with `planck`,
  `rosseland`, `mixed` each `[nT, nP, nBands]` (linear; `mixed` is the `2^(-τ/0.35)` Planck↔Rosseland
  blend), plus `T`/`p` (linear), `members_per_band`, `n_splits`, the authoritative
  `group_tau_edges` / `group_lam_edges` descriptor, `lambda_bin_edges`, `split_along_lambda`
  (`int8[N]`, empty unless split-flag mode), and (uniform mode with ≥2 λ cells, and columns
  mode) the ragged `tau_bin_edges` / `n_tau_per_lambda` / `tau_edges_concat`. Empty bands are NaN.
- **`.dat`** (C-format binary, `build_kappa_band_comparison` + `write_kappa_4_band_comparison`),
  named per mode (the variants are not yet unified): `kappa_<nBands>band_tg<..>_sp<..>_tau_<edges>_lam_<edges>.dat`
  (single λ cell), `kappa_<nBands>band_lm<L>_tg<g0-g1-..>_sp<..>_lam_<edges>.dat` (uniform, ≥2 λ
  cells), `kappa_<nBands>band_lm<L>_sl<10..>_sp<..>_tau_<edges>_lam_<edges>.dat` (split-flag; `sl`
  is the flags as a 1/0 string), `kappa_<nBands>band_pt_sp<..>_tau_<edges>_lam_<min>_<max>_cuts_<g0>-<g1>-...dat`
  (per-tau-group λ; `x` = unsplit), or `kappa_<nBands>band_col_sp<..>_lam_<edges>_taus_<c0>-<c1>-...dat`
  (columns; shared λ edges + outer τ window + each column's interior τ cuts, `x` = unsplit,
  `+` joins multiple cuts in one column). The optimizer/download
  path, which writes via an explicit `binning_tree`, emits `kappa_<nBands>band_tree<Nleaves>_sp<..>_<short-hash>.dat`
  (leaf count + a blake2s hash of the canonical tree; the full tree lives in the `.npy`). Matches `tausort.c output()`:
  `kap_mean = ln(mixed)` as `[nBands, NT, Np]`, `B_band = ln(...)`, axes `tab_T/tab_p = log10(T)/log10(p)`
  (= `odf.T`/`odf.P`). Round-trips through `read_kappa_4_band_comparison`; its `kap_mean` equals
  `ln(mixed)` from the `.npy`.

**The archived `kappa_*band_*.dat` tables in the repo root were written at `smooth_window=7`**,
the default when they were produced, not the present 15. They reproduce to ~1e-6 only at 7; at 15
the same binning differs by up to 2.2 in `ln(kappa)`. Re-score at 7 against an archived table, or
regenerate it at 15. (See `trees/README.md` "Provenance of the archived opacity tables".)

`nSplits` is set by `--n-splits` (default 3 = low/mid/high) and is independent of `--refine-mid`
(off by default; the flag only affects the diagnostic overlap table and the
`sorted_weighted_opacity_per_tau_bin.jpg` plot). The segment boundaries come from
`_segment_breaks_vectorized`, the N-segment tail-break search: the log-sorted, Planck-weighted
opacity curve of a group is smoothed and cut into N pieces by least-squares lines, with the
low tail capped at 20% of the members, the high tail at 10% and every interior piece at 20%
(relaxed for N > 3); N=3 reproduces the historical 3-segment search bit for bit.
`--min-opacity-delta` (default 1.0) gates the split: a group whose bottom
weighted-opacity dynamic range (max/min) is below it stays a single band. `--split-mode`
selects the boundary rule (`fitted` | `equal_count` | `equal_log_width`) and `--rank-mode` the
within-group rank (`weighted` | `raw_kappa`) — the alternatives of the split ablation. The
tree optimizer's leaf-count cap is `--max-groups` in `qrad_optimize.py` (default 8).

## Key Conventions

- Uses `uv` for package management (Python 3.12+), not pip/conda.
- `tausort.py` has inline script metadata (`# /// script`) so it can also run standalone via `uv run --script`.
- ODF values are stored as short integers; convert to float via `10^(ODF/1000)`.
- Wavelength grids use `FreqG` (frequency edges) with 329 edges for 328 bins.
- Saved opacity bands factorize as `band = group * nSplits + split` (`nSplits` = `--n-splits`, default 3: low/mid/high), where a `group` is a **guillotine-tree leaf** in τ-major DFS pre-order (τ cuts at the root, a λ-chain per τ band) — the canonical band order for **every** mode (the former uniform-per-cell layout is relabeled into this τ-major order). The `.npy` stores **linear** opacity with linear `T`/`p`; the `.dat` stores **natural-log** opacity (`kap_mean = ln(mixed)`) with `log10(T)`/`log10(p)` axes and a leading band axis `[nBands, NT, Np]`. The authoritative grouping is the per-group `group_tau_edges` / `group_lam_edges` descriptor; `tau_edges_per_lambda` / `split_along_lambda` in the `.npy` only record which CLI mode produced the tree.
- Version control uses plain `git` (native workflow).
- **Commit messages carry no AI authorship attribution** — never add `Co-Authored-By:` lines or "Generated with …" footers (the Claude Code / Codex boilerplate). Plain commit messages only.
- **Paper placeholders use `% TODO:`** — anything in `overleaf-paper/main.tex` promised for later (missing runs, unregenerated figures, unfilled authors) is marked with a `% TODO:` comment inline, never with prose like "will extend" or "in progress". `grep -c "TODO:" overleaf-paper/main.tex` lists them all.
