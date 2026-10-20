#!/usr/bin/env python
"""Cost model of one optimizer evaluation: where the time goes, and what it costs under load.

The paper's search-cost discussion used to attribute the cost of an evaluation to the
radiative-transfer solve. It is not: the band averaging over the ODF sub-bins dominates
(the transfer solve is a few percent of the evaluation). This script measures the split
from the inside and writes the numbers the paper quotes.

What it measures
----------------
1. **Stage breakdown** of one `qrad_core.score_binning` call, on the real pipeline:
   assign -> sort -> split -> band-average -> RTE -> residual. The attribution is made by
   wrapping the six functions the pipeline calls with monotonic-clock timers (the
   wrapper overhead is ~1 us per call against ~0.3 s per evaluation, i.e. < 0.001%), and
   is cross-checked against a `cProfile` run of the same calls (independent method, same
   order of magnitude per stage).
2. **Load dependence**: the same evaluation timed in 1, 2 and 4 concurrent processes.
   The band averaging streams ~0.5 GB of gathered ODF data per evaluation, so the machine
   is memory-bandwidth bound and the per-evaluation cost grows with the number of
   concurrent searches; every wall-clock number in the paper depends on this.
3. **Band-table memo** (`band_table_memo.py`): a prototype that memoizes each band's
   [nT, nP] opacity table by its member set, so a single-cut move reuses the bands it
   does not touch. Measured on exhaustive single-cut sweeps over the canonical cut
   positions (the same positions the paper's certification sweeps use), against the
   un-memoized pipeline, with a bit-identity check of every table.

Run from the repo root:

    uv run python runs_atm5g/costmodel/profile_eval.py

Writes `runs_atm5g/costmodel/cost_profile.json` and `cost_profile.md`.
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import json
import multiprocessing as mp
import os
import pstats
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "runs_atm5g" / "costmodel"))

from band_table_memo import BandTableMemo, install_memo, uninstall_memo  # noqa: E402

import qrad_core  # noqa: E402
import qrad_optimize as qo  # noqa: E402
import tausort as ts  # noqa: E402

DEFAULT_TREE = "trees/released/trees__best_436.json"

# The six pipeline stages, in call order.
STAGES = (
    ("assign", "tausort", "assign_tree"),
    ("sort", "tausort", "sort_weighted_opacity_per_tau_bin"),
    ("split", "tausort", "build_split_band_index"),
    ("band_average", "tausort", "calculate_tau_bin_opacities"),
    ("rte", "qrad_core", "_qrad_from_table"),
)


# --------------------------------------------------------------------------------------
# stage timing
# --------------------------------------------------------------------------------------
class StageTimer:
    """Accumulate per-stage wall time by wrapping the functions the pipeline calls."""

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self._saved: list[tuple[object, str, object]] = []

    def _wrap(self, module, name: str, key: str) -> None:
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.times[key] = self.times.get(key, 0.0) + (time.perf_counter() - t0)
                self.calls[key] = self.calls.get(key, 0) + 1

        self._saved.append((module, name, original))
        setattr(module, name, wrapper)

    def __enter__(self) -> StageTimer:
        modules = {"tausort": ts, "qrad_core": qrad_core}
        for key, module_name, func_name in STAGES:
            self._wrap(modules[module_name], func_name, key)
        # the transfer solve inside the RTE stage
        import rte

        self._wrap(rte.Solver, "solve_rte", "solve_rte")
        return self

    def __exit__(self, *exc) -> None:
        for module, name, original in self._saved:
            setattr(module, name, original)
        self._saved.clear()


def stage_breakdown(model: str, tree: dict, n_evals: int) -> dict:
    """Time the six pipeline stages over `n_evals` evaluations (warm process)."""
    totals = []
    rms_values = []
    timer = StageTimer()
    with timer:
        for _ in range(n_evals):
            t0 = time.perf_counter()
            res = qrad_core.score_binning(None, None, None, model=model, binning_tree=tree)
            totals.append(time.perf_counter() - t0)
            rms_values.append(float(res["rms"]))
    wall = float(sum(totals))
    stages = {}
    for key, _module, _func in STAGES:
        t = timer.times.get(key, 0.0)
        stages[key] = {
            "seconds_total": t,
            "seconds_per_eval": t / n_evals,
            "share_percent": 100.0 * t / wall,
            "calls_per_eval": timer.calls.get(key, 0) / n_evals,
        }
    # the transfer solve inside the RTE stage
    t_solve = timer.times.get("solve_rte", 0.0)
    stages["solve_rte"] = {
        "seconds_total": t_solve,
        "seconds_per_eval": t_solve / n_evals,
        "share_percent": 100.0 * t_solve / wall,
        "calls_per_eval": timer.calls.get("solve_rte", 0) / n_evals,
    }
    attributed = sum(timer.times.get(key, 0.0) for key, _m, _f in STAGES)
    stages["residual_and_overhead"] = {
        "seconds_total": wall - attributed,
        "seconds_per_eval": (wall - attributed) / n_evals,
        "share_percent": 100.0 * (wall - attributed) / wall,
        "calls_per_eval": 0.0,
    }
    return {
        "n_evals": n_evals,
        "wall_seconds": wall,
        "seconds_per_eval_mean": wall / n_evals,
        "seconds_per_eval_median": statistics.median(totals),
        "seconds_per_eval_min": min(totals),
        "seconds_per_eval_max": max(totals),
        "rms": rms_values[0],
        "stages": stages,
    }


def cprofile_breakdown(model: str, tree: dict, n_evals: int) -> dict:
    """Independent attribution of the same stages with cProfile (cumtime per function)."""
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(n_evals):
        qrad_core.score_binning(None, None, None, model=model, binning_tree=tree)
    profiler.disable()
    stats = pstats.Stats(profiler)
    wanted = {
        ("tausort.py", "assign_tree"): "assign",
        ("tausort.py", "sort_weighted_opacity_per_tau_bin"): "sort",
        ("tausort.py", "build_split_band_index"): "split",
        ("tausort.py", "calculate_tau_bin_opacities"): "band_average",
        ("qrad_core.py", "_qrad_from_table"): "rte",
        ("rte.py", "solve_rte"): "solve_rte",
    }
    out: dict[str, dict] = {}
    for key in wanted.values():
        out[key] = {"cumtime_seconds": 0.0, "seconds_per_eval": 0.0, "calls": 0}
    # cProfile's raw entry is (primitive calls, total calls, self time, cumulative time, callers);
    # the cumulative time (index 3) is the stage's inclusive cost.
    for (fn, _ln, fcn), (_cc, nc, _tt, ct, _callers) in stats.stats.items():
        for (filename, func), key in wanted.items():
            if fn.endswith(filename) and fcn == func:
                out[key]["cumtime_seconds"] += ct
                out[key]["calls"] += nc
    for key in out:
        out[key]["seconds_per_eval"] = out[key]["cumtime_seconds"] / n_evals
    total = stats.total_tt
    for key in out:
        out[key]["share_percent"] = 100.0 * out[key]["cumtime_seconds"] / total if total else 0.0
    out["total_seconds"] = total
    out["seconds_per_eval"] = total / n_evals
    return out


# --------------------------------------------------------------------------------------
# concurrency
# --------------------------------------------------------------------------------------
def _worker(model: str, tree: dict, n_evals: int) -> tuple[list[float], float]:
    """One concurrent process: warm the caches, then time `n_evals` evaluations.

    Returns the per-evaluation times and the process' peak resident set size (bytes).
    """
    import resource

    qrad_core.precompute(model)
    qrad_core.reference(model)
    for _ in range(2):  # warm-up: first touch of the ~0.5 GB gathered tables
        qrad_core.score_binning(None, None, None, model=model, binning_tree=tree)
    times = []
    for _ in range(n_evals):
        t0 = time.perf_counter()
        qrad_core.score_binning(None, None, None, model=model, binning_tree=tree)
        times.append(time.perf_counter() - t0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024  # macOS reports bytes, Linux kilobytes
    return times, rss_bytes


def concurrency(model: str, tree: dict, proc_counts: list[int], n_evals: int) -> list[dict]:
    """Per-evaluation cost with 1, 2, ... concurrent processes (all doing the same work)."""
    results = []
    ctx = mp.get_context("spawn")
    for n_proc in proc_counts:
        swap_before = _swap_used()
        t0 = time.perf_counter()
        with ctx.Pool(processes=n_proc) as pool:
            per_worker = pool.starmap(_worker, [(model, tree, n_evals)] * n_proc)
        wall = time.perf_counter() - t0
        swap_after = _swap_used()
        times = [times for times, _rss in per_worker]
        rss = [rss for _times, rss in per_worker]
        flat = [t for one in times for t in one]
        median = statistics.median(flat)
        results.append(
            {
                "processes": n_proc,
                "evaluations_per_process": n_evals,
                "wall_seconds": wall,
                "seconds_per_eval_median": median,
                "seconds_per_eval_mean": statistics.mean(flat),
                "seconds_per_eval_max": max(flat),
                # steady-state throughput: the timed evaluations only (the wall
                # clock above also carries each worker's precompute).
                "throughput_evals_per_second": n_proc / median,
                "per_worker_medians": [statistics.median(one) for one in times],
                "peak_rss_gb_per_process": max(rss) / 1e9,
                "swap_used_gb_during": max(0.0, (swap_after - swap_before) / 1e9),
            }
        )
    return results


def _swap_used() -> int:
    """Swap usage in bytes (0 on platforms without sysctl)."""
    try:
        import re
        import subprocess

        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return 0
        m = re.search(r"used\s*=\s*([\d.]+)\s*([MG])", out.stdout)
        if not m:
            return 0
        value = float(m.group(1))
        return int(value * (1e9 if m.group(2) == "G" else 1e6))
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------------------
# band-table memo
# --------------------------------------------------------------------------------------
def _move_cut(tree: dict, path: list[str], value: float) -> dict:
    """Copy of `tree` with the cut at `path` moved to `value`."""
    out = copy.deepcopy(tree)
    node = out["root"]
    for key in path[:-1]:
        node = node[key]
    node["at"] = float(value)
    return out


def _sweep_positions(model: str, tree: dict, path: list[str], axis: str, limit: int, span: float | None) -> list[float]:
    """Canonical cut positions along `axis` for the cut at `path`.

    The positions are the *canonical* ones (one per gap between consecutive distinct
    sub-bin coordinates, plus the Rosseland-level thresholds for tau): every cut inside
    one gap induces the same partition, so these are the positions that actually change
    the score. `span` restricts them to a +/- window around the cut's current value
    (the range the polish and root-release phases sweep); None means the whole axis.
    """
    inv = qrad_core.inv_for(model)
    tw = tree["window_tau"]
    lw = tree["window_lam"]
    node = tree["root"]
    for key in path[:-1]:
        node = node[key]
    current = float(node["at"])
    if axis == "tau":
        positions = qo.canonical_tau_positions(inv, tau_window=tw, lam_window=lw)
    else:
        # canonical lambda positions: the distinct in-window sub-bin lambda coordinates
        x = np.asarray(inv["bin_x_all"], dtype=float)
        y = np.asarray(inv["bin_y_all"], dtype=float)
        in_win = (x >= lw[0]) & (x < lw[1]) & (y >= tw[0]) & (y < tw[1])
        positions = qo.canonical_axis_positions(x[in_win], lw[0], lw[1], qo.MIN_GAP_LAM)
    if span is not None:
        positions = [p for p in positions if current - span <= p <= current + span]
    positions = [float(p) for p in positions]
    if limit and len(positions) > limit:
        step = len(positions) / limit
        positions = [positions[int(i * step)] for i in range(limit)]
    return positions


def memo_sweep(model: str, tree: dict, label: str, path: list[str], axis: str, limit: int, span: float | None) -> dict:
    """Time a single-cut sweep with and without the band-table memo, and check the scores."""
    positions = _sweep_positions(model, tree, path, axis, limit, span)
    n = len(positions)

    # baseline: the library pipeline
    base_times = []
    base_rms = []
    for p in positions:
        moved = _move_cut(tree, path, p)
        t0 = time.perf_counter()
        res = qrad_core.score_binning(None, None, None, model=model, binning_tree=moved)
        base_times.append(time.perf_counter() - t0)
        base_rms.append(float(res["rms"]))

    # memoized: same pipeline, band tables cached by member set
    memo = BandTableMemo()
    original = install_memo(memo)
    try:
        memo_times = []
        memo_rms = []
        for p in positions:
            moved = _move_cut(tree, path, p)
            t0 = time.perf_counter()
            res = qrad_core.score_binning(None, None, None, model=model, binning_tree=moved)
            memo_times.append(time.perf_counter() - t0)
            memo_rms.append(float(res["rms"]))
    finally:
        uninstall_memo(original)

    # cold memo: one evaluation with an empty cache (the worst case)
    cold = BandTableMemo()
    original = install_memo(cold)
    try:
        moved = _move_cut(tree, path, positions[0])
        t0 = time.perf_counter()
        qrad_core.score_binning(None, None, None, model=model, binning_tree=moved)
        cold_time = time.perf_counter() - t0
    finally:
        uninstall_memo(original)

    base_total = float(sum(base_times))
    memo_total = float(sum(memo_times))
    return {
        "label": label,
        "axis": axis,
        "cut_path": path,
        "n_positions": n,
        "baseline_seconds_total": base_total,
        "baseline_seconds_per_eval": base_total / n,
        "memo_seconds_total": memo_total,
        "memo_seconds_per_eval": memo_total / n,
        "speedup": base_total / memo_total if memo_total else float("nan"),
        "cold_memo_seconds": cold_time,
        "cache_hits": memo.hits,
        "cache_misses": memo.misses,
        "cache_hit_rate": memo.hits / max(1, memo.hits + memo.misses),
        "cache_mb": memo.cache_bytes / 1e6,
        "rows_copied": memo.rows_copied,
        "rms_identical": base_rms == memo_rms,
        "rms_min": min(base_rms),
        "rms_max": max(base_rms),
    }


def memo_bit_identity(model: str, tree: dict) -> dict:
    """Check that the memoized tables are bit-identical to the library's."""
    inv = qrad_core.inv_for(model)
    root = tree["root"]
    tw, lw = tree["window_tau"], tree["window_lam"]
    band_index = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], root, tw, lw)
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))
    group_tau_edges, _ = ts.build_group_specs_tree(root, [clamped_top, float(tw[1])], lw)
    n_groups = int(group_tau_edges.shape[0])
    sorted_per_bin = ts.sort_weighted_opacity_per_tau_bin(
        atm=inv["atm"],
        odf=inv["odf"],
        interpolated_opacity=inv["interpolated_opacity"],
        tau_rosseland=inv["tau_ross"],
        band_index=band_index,
        group_tau_edges=group_tau_edges,
        wavelength_grid_subbins_centers=inv["wl_centers"],
        write_debug_json=False,
        verbose=False,
        rank_mode="weighted",
    )
    split_band_index = ts.build_split_band_index(
        sorted_per_bin,
        n_subbin_points=len(band_index),
        n_groups=n_groups,
        n_splits=3,
        smooth_window=15,
        min_opacity_delta=1.0,
        split_mode="fitted",
    )
    n_bands = n_groups * 3
    pre = dict(inv["band_pre"])
    pre["odf_submajor"] = inv["odf_submajor"]
    pre["cont_submajor"] = inv["cont_submajor"]
    pre["kappa_total"] = inv["kappa_total"]
    lib = ts.calculate_tau_bin_opacities(
        odf=inv["odf"], cont=inv["cont"], band_index=split_band_index, n_bins=n_bands, pre=pre
    )
    memo = BandTableMemo()
    got = memo.calculate(inv["odf"], inv["cont"], split_band_index, n_bands, 0.35, pre=pre)
    checks = {}
    for key in ("kappa_planck", "kappa_rosseland", "kappa_mixed", "B_band", "dBdT_band", "members_per_band"):
        checks[key] = bool(np.array_equal(lib[key], got[key]))
    return {
        "n_groups": n_groups,
        "n_bands": n_bands,
        "tables_bit_identical": checks,
        "all_identical": all(checks.values()),
    }


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def _fmt_seconds(x: float) -> str:
    return f"{x:.3f}"


def write_markdown(path: Path, report: dict) -> None:
    lines = []
    add = lines.append
    add("# Cost profile of one optimizer evaluation")
    add("")
    add(f"Generated {report['generated']} by `runs_atm5g/costmodel/profile_eval.py`.")
    add("")
    add(f"* model: `{report['model']}`, tree: `{report['tree']}` (the cap-5 winner)")
    add(f"* machine: {report['machine']['cpu_count']} logical cores, {report['machine']['machine']}")
    add(
        f"* setup: n_splits = 3, scoring window log10(tau_Ross) in "
        f"{report['setup']['window']}, {report['setup']['n_evals']} timed evaluations, warm process"
    )
    add("")

    sb = report["stage_breakdown"]
    add("## 1. Stage breakdown of one evaluation")
    add("")
    add(
        f"One evaluation takes **{sb['seconds_per_eval_mean']:.3f} s** "
        f"(median {sb['seconds_per_eval_median']:.3f} s, range {sb['seconds_per_eval_min']:.3f}"
        f"--{sb['seconds_per_eval_max']:.3f} s), rms {sb['rms']:.4e}."
    )
    add("")
    add("| stage | s / eval | share |")
    add("|---|---:|---:|")
    order = ["assign", "sort", "split", "band_average", "rte", "solve_rte", "residual_and_overhead"]
    labels = {
        "assign": "assign sub-bins to leaves (`assign_tree`)",
        "sort": "sort weighted opacity per group",
        "split": "split groups into opacity segments",
        "band_average": "**band averaging over the ODF** (`calculate_tau_bin_opacities`)",
        "rte": "RTE stage (interp + transfer solve)",
        "solve_rte": "of which: the transfer solve (`Solver.solve_rte`)",
        "residual_and_overhead": "residual, rms and call overhead",
    }
    for key in order:
        st = sb["stages"][key]
        add(f"| {labels[key]} | {_fmt_seconds(st['seconds_per_eval'])} | {st['share_percent']:.1f} % |")
    add("")
    cp = report["cprofile_crosscheck"]
    add("Cross-check with an independent `cProfile` attribution of the same calls:")
    add("")
    add("| stage | cProfile s / eval | share |")
    add("|---|---:|---:|")
    for key in ("assign", "sort", "split", "band_average", "rte", "solve_rte"):
        st = cp[key]
        add(f"| {key} | {_fmt_seconds(st['seconds_per_eval'])} | {st['share_percent']:.1f} % |")
    add("")

    add("## 2. Load dependence")
    add("")
    add("| concurrent processes | s / eval (median) | s / eval (mean) | throughput (eval/s) | peak RSS / process |")
    add("|---:|---:|---:|---:|---:|")
    for c in report["concurrency"]:
        add(
            f"| {c['processes']} | {c['seconds_per_eval_median']:.3f} | {c['seconds_per_eval_mean']:.3f} | "
            f"{c['throughput_evals_per_second']:.2f} | {c.get('peak_rss_gb_per_process', float('nan')):.2f} GB |"
        )
    add("")
    for c in report["concurrency"]:
        if c.get("swap_used_gb_during", 0.0) > 0.05:
            add(
                f"* the {c['processes']}-process case needed {c['swap_used_gb_during']:.1f} GB of swap: "
                f"{c.get('peak_rss_gb_per_process', 0.0):.1f} GB resident per process does not fit in the "
                f"{report['machine'].get('ram_gb', 0):.0f} GB of RAM, so this point is swap-bound."
            )
    add("")
    if report["concurrency"]:
        one = report["concurrency"][0]["seconds_per_eval_median"]
        add(f"Wall-clock implications of the single-process cost ({one:.3f} s per evaluation):")
        add("")
        add("| budget | evaluations | wall clock, 1 process |")
        add("|---|---:|---:|")
        for label, n_eval in (("staged search (Sect. 2.4)", 880), ("root-complete enumeration (Sect. 4)", 20133)):
            add(f"| {label} | {n_eval} | {n_eval * one / 60:.1f} min |")
        add("")

    memo = report["memo"]
    add("## 3. Band-table memo (prototype)")
    add("")
    if not memo["bit_identity"]:
        add("(not measured in this run)")
        add("")
    else:
        add(
            f"Bit-identity of the memoized tables against the library: "
            f"**{'all identical' if memo['bit_identity']['all_identical'] else 'MISMATCH'}** "
            f"({memo['bit_identity']['n_groups']} groups, {memo['bit_identity']['n_bands']} bands)."
        )
        add("")
    add("| sweep | positions | baseline s / eval | memo s / eval | speed-up | hit rate |")
    add("|---|---:|---:|---:|---:|---:|")
    for s in memo["sweeps"]:
        add(
            f"| {s['label']} | {s['n_positions']} | {s['baseline_seconds_per_eval']:.3f} | "
            f"{s['memo_seconds_per_eval']:.3f} | {s['speedup']:.2f}x | {s['cache_hit_rate'] * 100:.0f} % |"
        )
    add("")
    for s in memo["sweeps"]:
        add(
            f"* {s['label']}: cold memo (empty cache) {s['cold_memo_seconds']:.3f} s; "
            f"rms identical to the un-memoized pipeline: {s['rms_identical']}; "
            f"cache {s.get('cache_mb', 0.0):.0f} MB after the sweep."
        )
    add("")
    path.write_text("\n".join(lines) + "\n")


def machine_info() -> dict:
    info = {
        "cpu_count": os.cpu_count(),
        "machine": os.uname().machine if hasattr(os, "uname") else "unknown",
        "platform": sys.platform,
    }
    try:
        import subprocess

        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            info["cpu"] = out.stdout.strip()
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            info["ram_gb"] = int(out.stdout.strip()) / 1e9
    except Exception:
        pass
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=qrad_core.DEFAULT_MODEL, help="atmosphere under models/")
    ap.add_argument("--tree", default=DEFAULT_TREE, help="tree JSON (relative to the repo root)")
    ap.add_argument("--n-evals", type=int, default=10, help="timed evaluations for the stage breakdown")
    ap.add_argument("--procs", type=int, nargs="*", default=[1, 2, 4], help="concurrency levels")
    ap.add_argument("--proc-evals", type=int, default=5, help="evaluations per concurrent process")
    ap.add_argument("--sweep-limit", type=int, default=60, help="max cut positions per memo sweep")
    ap.add_argument("--out-dir", default=str(REPO / "runs_atm5g" / "costmodel"))
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--skip-memo", action="store_true")
    args = ap.parse_args()

    tree_path = Path(args.tree)
    if not tree_path.is_absolute():
        tree_path = REPO / tree_path
    tree = json.loads(tree_path.read_text())

    print(f"[profile] model={args.model} tree={tree_path}", flush=True)
    t0 = time.perf_counter()
    qrad_core.precompute(args.model)
    qrad_core.reference(args.model)
    print(f"[profile] caches warm in {time.perf_counter() - t0:.1f} s", flush=True)

    print("[profile] stage breakdown ...", flush=True)
    breakdown = stage_breakdown(args.model, tree, args.n_evals)
    print("[profile] cProfile cross-check ...", flush=True)
    crosscheck = cprofile_breakdown(args.model, tree, max(3, args.n_evals // 2))

    conc = []
    if not args.skip_concurrency:
        for n_proc in args.procs:
            print(f"[profile] concurrency: {n_proc} process(es) ...", flush=True)
            conc.extend(concurrency(args.model, tree, [n_proc], args.proc_evals))

    memo = {"bit_identity": {}, "sweeps": []}
    if not args.skip_memo:
        print("[profile] memo bit-identity ...", flush=True)
        memo["bit_identity"] = memo_bit_identity(args.model, tree)
        sweeps = [
            # (label, cut path, axis, +/- window around the cut, max positions)
            ("root tau cut (2 leaves invalidated)", ["at"], "tau", None, 0),
            ("inner tau cut at 1.05 (2 leaves invalidated)", ["lo", "lo", "at"], "tau", 1.0, 0),
            ("lambda cut at 3.82 (4 leaves invalidated)", ["lo", "at"], "lam", 0.5, args.sweep_limit),
        ]
        for label, path, axis, span, limit in sweeps:
            print(f"[profile] memo sweep: {label} ...", flush=True)
            memo["sweeps"].append(memo_sweep(args.model, tree, label, path, axis, limit, span))

    report = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": machine_info(),
        "model": args.model,
        "tree": str(tree_path.relative_to(REPO)) if tree_path.is_relative_to(REPO) else str(tree_path),
        "setup": {
            "n_evals": args.n_evals,
            "n_splits": 3,
            "window": list(qrad_core.WINDOW),
            "smooth_window": 15,
            "split_mode": "fitted",
            "rank_mode": "weighted",
        },
        "stage_breakdown": breakdown,
        "cprofile_crosscheck": crosscheck,
        "concurrency": conc,
        "memo": memo,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cost_profile.json").write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(out_dir / "cost_profile.md", report)
    print(f"[profile] wrote {out_dir / 'cost_profile.json'} and {out_dir / 'cost_profile.md'}")


if __name__ == "__main__":
    main()
