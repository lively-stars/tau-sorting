#!/usr/bin/env python3
"""Band-budget driver: the (groups x opacity-splits) trade at equal band budget.

Two kinds of cells are produced and labelled as such in the output JSON:

* ``rescored``  — an existing tiling (one of the released trees) re-scored at a
  different opacity-split count.  No search: the tiling is fixed, only the
  number of opacity segments per group changes.
* ``optimized`` — a full ``qrad_optimize.py`` run at a given (leaf cap,
  opacity-split count) pair, with the paper's settings (staged path, budget
  ``--max-evals`` plus the root-release allowance, window [-5, 3], smooth
  window 15, G2_1D.dat).  The tiling is searched for that split count.

The script is re-runnable and deterministic: the RNG seed of every optimizer
run is passed with ``--seed`` and recorded, and every cell is written to the
JSON as soon as it finishes (so a partial run is still usable).

Usage
-----
    uv run python runs_atm5g/bandsplit/run_band_budget.py --stage rescored
    uv run python runs_atm5g/bandsplit/run_band_budget.py --stage optimized --seed 0
    uv run python runs_atm5g/bandsplit/run_band_budget.py --stage optimized --seed 1

Outputs (next to this script):
    band_budget.json   machine-readable, one record per cell
    band_budget.md     human-readable tables
    trees/             the optimized tilings (one JSON per optimized cell)
    logs/              the optimizer stdout of every optimized cell
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT_JSON = HERE / "band_budget.json"
OUT_MD = HERE / "band_budget.md"
TREE_DIR = HERE / "trees"
LOG_DIR = HERE / "logs"

MODEL = "G2_1D.dat"
WINDOW = (-5.0, 3.0)
SMOOTH_WINDOW = 15
MAX_EVALS = 800
RELEASE_ROOT_EVALS = 80
MAX_SECONDS = 3600.0

# The released tilings that are re-scored at several split counts.
RESCORE_TREES = {
    "trees__best_436": "trees/released/trees__best_436.json",
    "trees__seed5g_3": "trees/released/trees__seed5g_3.json",
    "trees__cap6_best": "trees/released/trees__cap6_best.json",
    "trees__cap4_best": "trees/released/trees__cap4_best.json",
    "trees__cap3_best": "trees/released/trees__cap3_best.json",
    "trees__cap2_best": "trees/released/trees__cap2_best.json",
}
RESCORE_SPLITS = (1, 2, 3, 4, 5, 6)

# (groups, splits) cells of the equal-band-budget matrix.
BUDGET_MATRIX = [
    # budget 15
    (5, 3),
    (3, 5),
    (15, 1),
    # budget 18
    (6, 3),
    (9, 2),
    (18, 1),
    # budget 24
    (8, 3),
    (12, 2),
    (24, 1),
    (6, 4),
    (5, 5),
    (4, 6),
]


def _repo_path(rel: str) -> Path:
    return REPO / rel


def _load_json(path: Path):
    with open(path) as fh:
        return json.load(fh)


def _dump_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")
    tmp.replace(path)


def _record_key(rec: dict) -> str:
    return f"{rec['mode']}:{rec.get('tree', '')}:{rec['groups']}x{rec['splits']}:s{rec.get('seed', '')}"


def _load_records() -> list[dict]:
    if not OUT_JSON.exists():
        return []
    try:
        data = _load_json(OUT_JSON)
    except (json.JSONDecodeError, OSError):
        return []
    return data.get("cells", []) if isinstance(data, dict) else list(data)


def _save_records(records: list[dict], extra: dict | None = None) -> None:
    payload = {
        "setup": {
            "model": MODEL,
            "window": list(WINDOW),
            "smooth_window": SMOOTH_WINDOW,
            "max_evals": MAX_EVALS,
            "release_root_evals": RELEASE_ROOT_EVALS,
            "objective": "rms of (Q_rad^bin - Q_rad^full)/rho over log10(tau_Ross) in [-5, 3]",
            "scorer": "qrad_core.score_binning (tree mode)",
            "note": (
                "mode=optimized: full qrad_optimize.py run at that (leaf cap, split count); "
                "mode=rescored: an existing released tiling re-scored at that split count "
                "(no search)."
            ),
        },
        "cells": records,
    }
    if extra:
        payload.update(extra)
    _dump_json(OUT_JSON, payload)


# --------------------------------------------------------------------------- rescored
def stage_rescored(splits=RESCORE_SPLITS) -> list[dict]:
    """Re-score every released tree at several opacity-split counts."""
    sys.path.insert(0, str(REPO))
    import qrad_core  # noqa: PLC0415

    qrad_core.precompute(MODEL)
    records = _load_records()
    known = {_record_key(r) for r in records}
    for tag, rel in RESCORE_TREES.items():
        path = _repo_path(rel)
        if not path.exists():
            print(f"[rescored] SKIP {tag}: {rel} missing", flush=True)
            continue
        tree = _load_json(path)
        n_leaves = _count_leaves(tree["root"])
        for s in splits:
            t0 = time.perf_counter()
            r = qrad_core.score_binning(
                None,
                None,
                None,
                MODEL,
                binning_tree=tree,
                n_splits=s,
                window=WINDOW,
                smooth_window=SMOOTH_WINDOW,
            )
            rec = {
                "mode": "rescored",
                "tree": rel,
                "tree_tag": tag,
                "model": MODEL,
                "groups": int(r["n_groups"]),
                "leaves": n_leaves,
                "splits": int(s),
                "bands": int(r["n_bands"]),
                "budget": int(r["n_bands"]),
                "rms": float(r["rms"]),
                "max_abs": float(r["max_abs"]),
                "n_empty": int(r["n_empty"]),
                "n_evals": 0,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "seed": None,
                "cli": (
                    'uv run python -c "import json, qrad_core; '
                    f"qrad_core.score_binning(None, None, None, '{MODEL}', "
                    f"binning_tree=json.load(open('{rel}')), n_splits={s}, "
                    f'window={list(WINDOW)}, smooth_window={SMOOTH_WINDOW})"'
                ),
            }
            key = _record_key(rec)
            if key in known:
                continue
            records.append(rec)
            known.add(key)
            _save_records(records)
            print(
                f"[rescored] {tag} splits={s} bands={r['n_bands']} rms={r['rms']:.4e}",
                flush=True,
            )
    return records


# --------------------------------------------------------------------------- optimized
def _optimize_cmd(groups: int, splits: int, seed: int, tree_path: Path, log_path: Path) -> list[str]:
    return [
        "uv",
        "run",
        "python",
        "qrad_optimize.py",
        "--model",
        MODEL,
        "--max-groups",
        str(groups),
        "--n-splits",
        str(splits),
        "--max-evals",
        str(MAX_EVALS),
        "--max-seconds",
        str(MAX_SECONDS),
        "--release-root-evals",
        str(RELEASE_ROOT_EVALS),
        "--window-lo",
        str(WINDOW[0]),
        "--window-hi",
        str(WINDOW[1]),
        "--smooth-window",
        str(SMOOTH_WINDOW),
        "--seed",
        str(seed),
        "--save-tree",
        str(tree_path),
    ]


def _run_optimized(groups: int, splits: int, seed: int) -> dict:
    tag = f"g{groups}_s{splits}_seed{seed}"
    tree_path = TREE_DIR / f"budget{groups * splits}_{tag}.json"
    log_path = LOG_DIR / f"{tag}.log"
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = _optimize_cmd(groups, splits, seed, tree_path, log_path)
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        log.write("# " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - t0
    rec = {
        "mode": "optimized",
        "tree": str(tree_path.relative_to(REPO)),
        "model": MODEL,
        "groups": groups,
        "splits": splits,
        "bands": groups * splits,
        "budget": groups * splits,
        "seed": seed,
        "elapsed_s": round(elapsed, 1),
        "cli": " ".join(cmd),
        "log": str(log_path.relative_to(REPO)),
        "returncode": proc.returncode,
    }
    if proc.returncode != 0 or not tree_path.exists():
        rec["rms"] = None
        rec["error"] = f"optimizer exited with {proc.returncode}"
        print(f"[optimized] FAIL {tag} rc={proc.returncode} (see {log_path})", flush=True)
        return rec
    # Re-score the optimized tree with the same scorer the paper uses.
    sys.path.insert(0, str(REPO))
    import qrad_core  # noqa: PLC0415

    qrad_core.precompute(MODEL)
    tree = _load_json(tree_path)
    r = qrad_core.score_binning(
        None,
        None,
        None,
        MODEL,
        binning_tree=tree,
        n_splits=splits,
        window=WINDOW,
        smooth_window=SMOOTH_WINDOW,
    )
    rec["rms"] = float(r["rms"])
    rec["max_abs"] = float(r["max_abs"])
    rec["n_groups"] = int(r["n_groups"])
    rec["n_bands"] = int(r["n_bands"])
    rec["n_empty"] = int(r["n_empty"])
    rec["leaves"] = _count_leaves(tree["root"])
    # n_evals / rms from the optimizer log
    rec["n_evals"] = _parse_evals(log_path)
    rec["optimizer_rms"] = _parse_rms(log_path)
    print(
        f"[optimized] {tag} bands={groups * splits} rms={rec['rms']:.4e} ({rec['n_evals']} evals, {elapsed:.0f}s)",
        flush=True,
    )
    return rec


def _count_leaves(node) -> int:
    if node.get("leaf") or "axis" not in node:
        return 1
    return _count_leaves(node["lo"]) + _count_leaves(node["hi"])


def _parse_evals(log_path: Path) -> int | None:
    for line in reversed(log_path.read_text(errors="ignore").splitlines()):
        if "evals in" in line:
            for tok in line.replace("(", " ").replace(")", " ").split():
                if tok.isdigit():
                    return int(tok)
    return None


def _parse_rms(log_path: Path) -> float | None:
    """The final rms of the optimizer run (the value after '->' in the DONE block)."""
    for line in log_path.read_text(errors="ignore").splitlines():
        if line.strip().startswith("rms:") and "->" in line:
            tail = line.split("->", 1)[1]
            for tok in tail.replace("(", " ").replace(")", " ").split():
                try:
                    return float(tok)
                except ValueError:
                    continue
    return None


def _refresh_parsed_fields(records: list[dict]) -> list[dict]:
    """Re-read the optimizer logs of the optimized cells (n_evals, final rms)."""
    for rec in records:
        if rec.get("mode") != "optimized":
            continue
        log = REPO / rec.get("log", "")
        if not log.exists():
            continue
        rec["n_evals"] = _parse_evals(log)
        rec["optimizer_rms"] = _parse_rms(log)
    return records


def stage_optimized(cells, seed: int, jobs: int = 1) -> list[dict]:
    records = _load_records()
    known = {_record_key(r) for r in records}

    todo = []
    done = {
        (r["groups"], r["splits"], r.get("seed"))
        for r in records
        if r["mode"] == "optimized" and r.get("rms") is not None
    }
    for groups, splits in cells:
        if (groups, splits, seed) in done:
            print(f"[optimized] SKIP g{groups} s{splits} seed {seed} (done)", flush=True)
            continue
        todo.append((groups, splits))

    def _task(cell):
        groups, splits = cell
        rec = _run_optimized(groups, splits, seed)
        return rec

    if jobs <= 1:
        results = [_task(c) for c in todo]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_task, todo))

    for rec in results:
        key = _record_key(rec)
        if key in known:
            records = [r for r in records if _record_key(r) != key]
        records.append(rec)
        _save_records(records)
    return records


# --------------------------------------------------------------------------- markdown
def write_markdown(records: list[dict]) -> None:
    lines = []
    lines.append("# Band budget: the (groups x opacity-splits) trade at equal band cost")
    lines.append("")
    lines.append(
        "Objective: rms of (Q_rad^bin - Q_rad^full)/rho over log10(tau_Ross) in [-5, 3], "
        f"model {MODEL}, smooth window {SMOOTH_WINDOW}. Lower is better."
    )
    lines.append("")
    lines.append("`optimized` = full qrad_optimize.py run at that (groups, splits) pair;")
    lines.append("`rescored` = an existing released tiling re-scored at that split count (no search).")
    lines.append("")

    lines.append("## Re-scored released tilings (fixed tiling, varying split count)")
    lines.append("")
    lines.append("| tiling | leaves | splits | bands | rms | mode |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for rec in records:
        if rec["mode"] != "rescored":
            continue
        lines.append(
            f"| {rec['tree_tag']} | {rec['leaves']} | {rec['splits']} | {rec['bands']} | "
            f"{rec['rms']:.4e} | {rec['mode']} |"
        )
    lines.append("")

    opt = [r for r in records if r["mode"] == "optimized" and r.get("rms") is not None]

    lines.append("## Equal-band-budget matrix (optimized cells, best over the seeds)")
    lines.append("")
    lines.append("| budget (bands) | groups | splits | rms (best of the seeds) | seeds | rms per seed | mode |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    seen: dict[tuple[int, int, int], list[dict]] = {}
    for rec in opt:
        seen.setdefault((rec["budget"], rec["groups"], rec["splits"]), []).append(rec)
    for (budget, groups, splits), recs in sorted(seen.items()):
        recs = sorted(recs, key=lambda r: r["seed"])
        best = min(recs, key=lambda r: r["rms"])
        per_seed = ", ".join(f"s{r['seed']}: {r['rms']:.3e}" for r in recs)
        lines.append(
            f"| {budget} | {groups} | {splits} | {best['rms']:.4e} | {len(recs)} | {per_seed} | {best['mode']} |"
        )
    lines.append("")

    lines.append("## Optimized cells in full (one row per seed)")
    lines.append("")
    lines.append("| budget (bands) | groups | splits | rms | n_evals | elapsed [s] | seed | mode | tree |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rec in sorted(opt, key=lambda r: (r["budget"], r["groups"], r["splits"], r["seed"])):
        lines.append(
            f"| {rec['budget']} | {rec['groups']} | {rec['splits']} | {rec['rms']:.4e} | "
            f"{rec.get('n_evals')} | {rec.get('elapsed_s')} | {rec.get('seed')} | "
            f"{rec['mode']} | {rec['tree']} |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"[md] {OUT_MD}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("rescored", "optimized", "all"), default="all")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed of the optimizer runs (recorded).")
    ap.add_argument("--jobs", type=int, default=1, help="parallel optimizer processes.")
    ap.add_argument(
        "--cells",
        default="",
        help="comma-separated groups:splits pairs (default: the full matrix).",
    )
    args = ap.parse_args()

    os.chdir(REPO)
    if args.stage in ("rescored", "all"):
        stage_rescored()
    if args.stage in ("optimized", "all"):
        cells = BUDGET_MATRIX
        if args.cells:
            cells = []
            for tok in args.cells.split(","):
                g, s = tok.split(":")
                cells.append((int(g), int(s)))
        stage_optimized(cells, args.seed, jobs=args.jobs)
    records = _refresh_parsed_fields(_load_records())
    _save_records(records)
    write_markdown(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
