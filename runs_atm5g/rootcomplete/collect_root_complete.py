"""Collect the root-complete runs into the machine-readable and human-readable artifacts.

Reads every driver output in this directory (`run_root_complete.py` writes one JSON per
run, incrementally) plus the staged-path controls (the campaign's own staged trees,
re-scored with the paper's defaults), and writes:

  * `root_complete.json` -- per model, per run-group, per branch: the canonical root
    position, the branch rms, the winner tree file, the coverage report, the eval budget,
    the exact CLI invocation, the seed and the elapsed wall time;
  * `root_complete.md`   -- the same in prose and tables.

A "run group" is one experiment: the runs whose tags agree (a full-scope run sharded over
two position ranges is one group, the matched-budget run is another).

Run from the repo root:  uv run python runs_atm5g/rootcomplete/collect_root_complete.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

WINDOW = (-5.0, 3.0)
SMOOTH = 15
PAPER_V2 = REPO / "runs_atm5g" / "paper_v2.json"
CONTROL_TREES = {
    "mean_atmosphere_group_05.dat": "trees/atm5g/mean_atmosphere_group_05_s0.json",
    "mean_atmosphere_group_06.dat": "trees/atm5g/mean_atmosphere_group_06_s0.json",
    "G2_1D.dat": "trees/atm5g/G2_1D_s0.json",
    "K4_p05.dat": "trees/atm5g/K4_p05_s0.json",
}


def _tag_base(tag: str) -> str:
    """Strip a shard suffix so the shards of one experiment group together."""
    return re.sub(r"-shard[0-9A-Za-z]+$", "", tag or "")


def _load_runs():
    runs = []
    for path in sorted(HERE.glob("*.json")):
        if path.name in ("root_complete.json",) or path.name.endswith("_tree.json"):
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if "model" not in data or "branches" not in data:
            continue
        data["_file"] = path.name
        runs.append(data)
    return runs


def _score_controls(models):
    """Re-score the staged-path control trees with the paper's defaults (window, smooth)."""
    import qrad_core as qc

    out = {}
    for model in models:
        tree_rel = CONTROL_TREES.get(model)
        if not tree_rel or not (REPO / tree_rel).exists():
            continue
        tree = json.loads((REPO / tree_rel).read_text())
        r = qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=SMOOTH)
        out[model] = {
            "staged_seed0_tree": tree_rel,
            "staged_seed0_rms": float(r["rms"]),
            "note": "campaign staged-path run, seed 0, re-scored with window [-5,3] and smooth window 15",
        }
    if PAPER_V2.exists():
        winners = json.loads(PAPER_V2.read_text()).get("winners", {})
        for name, w in winners.items():
            model = name if name.endswith(".dat") else f"{name}.dat"
            out.setdefault(model, {})
            out[model]["paper_v2_winner_tree"] = w.get("tree")
            out[model]["paper_v2_winner_rms"] = w.get("rms")
    return out


def _rescore_trees(models):
    """Re-score the saved winner trees (an independent check of the run's own rms)."""
    import qrad_core as qc

    out = {}
    for model, m in models.items():
        for g in m["groups"]:
            tf = g.get("best_tree_file")
            if not tf:
                continue
            path = REPO / tf if not Path(tf).is_absolute() else Path(tf)
            if not path.exists():
                continue
            tree = json.loads(path.read_text())
            r = qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=SMOOTH)
            out[(model, g["tag"])] = float(r["rms"])
    return out


def build(score_controls=True):
    runs = _load_runs()
    by_model: dict[str, list] = {}
    for r in runs:
        by_model.setdefault(r["model"], []).append(r)

    models = {}
    for model, mrs in sorted(by_model.items()):
        groups: dict[str, list] = {}
        for r in mrs:
            groups.setdefault(_tag_base(r.get("tag", "")), []).append(r)
        glist = []
        for tag, grp in sorted(groups.items()):
            branches = []
            seen_pos = set()
            for r in grp:
                for b in r.get("branches", []):
                    key = (round(b["root_tau_seed"], 9), b["index"])
                    if key in seen_pos:
                        continue
                    seen_pos.add(key)
                    branches.append(b)
            branches.sort(key=lambda b: b["root_tau_seed"])
            rms_vals = sorted(b["rms"] for b in branches)
            first = grp[0]
            cov0 = first.get("coverage") or {}
            n_evals = sum(int((r.get("result") or {}).get("n_evals") or 0) for r in grp)
            if not n_evals:  # a partial run: count the evaluations from the branch rows
                n_evals = sum(int(b.get("n_evals") or 0) for b in branches)
            n_branch_evals = (first.get("args") or {}).get("branch_evals")
            n_found = max(int(r.get("n_canonical_positions_found") or 0) for r in grp)
            n_canonical = max(int((r.get("coverage") or {}).get("n_canonical_positions") or 0) for r in grp) or n_found
            best = min(branches, key=lambda b: b["rms"]) if branches else None
            glist.append(
                {
                    "tag": tag,
                    "files": [r["_file"] for r in grp],
                    "status": "done" if all(r.get("status") == "done" for r in grp) else "partial",
                    "cli": first.get("cli", ""),
                    "seed": first.get("seed"),
                    "args": first.get("args", {}),
                    "alloc": cov0.get("alloc"),
                    "branch_evals": n_branch_evals,
                    "n_canonical_positions_found": n_found,
                    "n_canonical_positions": n_canonical,
                    "position_filters": [(r.get("coverage") or {}).get("position_filter") for r in grp],
                    "n_branches": len(branches),
                    "n_evals": n_evals,
                    "n_distinct_partitions_sum": sum(
                        int((r.get("coverage") or {}).get("n_distinct_partitions") or 0) for r in grp
                    ),
                    "best_rms": best["rms"] if best else None,
                    "best_root_tau_seed": best["root_tau_seed"] if best else None,
                    "best_root_tau_final": best.get("root_tau_final") if best else None,
                    "best_tree_file": next((r.get("tree_file") for r in grp if r.get("tree_file")), None),
                    "branch_rms": {
                        "min": rms_vals[0] if rms_vals else None,
                        "median": rms_vals[len(rms_vals) // 2] if rms_vals else None,
                        "max": rms_vals[-1] if rms_vals else None,
                    },
                    "elapsed": sum(float(r.get("elapsed") or 0.0) for r in grp),
                    "coverage_per_run": [
                        {
                            "file": r["_file"],
                            "coverage": r.get("coverage"),
                            "result": r.get("result"),
                            "elapsed": r.get("elapsed"),
                        }
                        for r in grp
                    ],
                    "branches": branches,
                }
            )
        models[model] = {"groups": glist, "control": {}}

    controls = _score_controls(sorted(models)) if score_controls else {}
    for model, c in controls.items():
        if model in models:
            models[model]["control"] = c

    if score_controls:
        for (model, tag), rms in _rescore_trees(models).items():
            for g in models[model]["groups"]:
                if g["tag"] == tag:
                    g["rescored_rms"] = rms

    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": {
            "phase": "root-complete staging",
            "description": (
                "Every canonical root tau cut of the atmosphere becomes a branch seed; a reduced, "
                "allocation-capable pipeline runs inside each branch with the root never frozen "
                "(allocation grid -> position polish -> topology search -> polish)."
            ),
            "canonical_positions": (
                "gap midpoints of the union of the in-window sub-bin tau coordinates and the "
                "Rosseland-level thresholds -log10 tau_ross[k] (the score is piecewise constant in "
                "the cut position); one representative per gap, min-gap filtered"
            ),
            "exact_partition_key": (
                "the sub-bin -> leaf assignment relabelled by first occurrence, byte-encoded "
                "(collision-free); the per-shard counts are summed over shards, so the union over "
                "shards is at most that sum"
            ),
            "window": list(WINDOW),
            "smooth_window": SMOOTH,
        },
        "models": models,
    }
    (HERE / "root_complete.json").write_text(json.dumps(out, indent=1))
    return out


def _fmt(v, spec=".3e"):
    if v is None:
        return "--"
    try:
        return format(float(v), spec)
    except (TypeError, ValueError):
        return str(v)


def markdown(out):
    lines = []
    A = lines.append
    A("# Root-complete staging (A3) -- results")
    A("")
    A(f"Generated {out['generated']} from the driver outputs in `runs_atm5g/rootcomplete/`.")
    A("")
    A("Every number states its evaluation budget. The control is the campaign's own staged-path")
    A("run for the same atmosphere (seed 0), re-scored with the paper's defaults")
    A("(window [-5, 3], smooth window 15).")
    A("")
    A("## Summary")
    A("")
    A(
        "| atmosphere | experiment | control (staged) rms | root-complete rms | evals (RC) | "
        "branches / canonical roots | distinct partitions |"
    )
    A("|---|---|---|---|---|---|---|")
    for model, m in sorted(out["models"].items()):
        ctl = m.get("control", {})
        ctl_rms = ctl.get("staged_seed0_rms")
        for g in m["groups"]:
            A(
                f"| {model} | {g['tag'] or '-'} | {_fmt(ctl_rms)} | {_fmt(g['best_rms'])} | "
                f"{g['n_evals']} | {g['n_branches']} / {g['n_canonical_positions_found']} | "
                f"{g['n_distinct_partitions_sum']} |"
            )
    A("")
    A("`rescored` is the independent re-scoring of the saved winner tree (same window and")
    A("smooth window); it must agree with the run's own rms.")
    A("")
    A("| atmosphere | experiment | root-complete rms | re-scored rms |")
    A("|---|---|---|---|")
    for model, m in sorted(out["models"].items()):
        for g in m["groups"]:
            A(f"| {model} | {g['tag'] or '-'} | {_fmt(g['best_rms'])} | {_fmt(g.get('rescored_rms'))} |")
    A("")
    A("## Per-run detail")
    A("")
    for model, m in sorted(out["models"].items()):
        ctl = m.get("control", {})
        if ctl:
            A(
                f"* control for {model}: {ctl.get('staged_seed0_tree')} -> "
                f"{_fmt(ctl.get('staged_seed0_rms'))}; paper_v2 winner "
                f"{ctl.get('paper_v2_winner_tree')} -> {_fmt(ctl.get('paper_v2_winner_rms'))}"
            )
        for g in m["groups"]:
            A(f"### {model} -- `{g['tag']}` ({g['status']})")
            A("")
            A(f"* CLI: `{g['cli']}`")
            A(f"* seed {g['seed']}, alloc {g['alloc']}, {g['branch_evals']} evaluations per branch")
            A(
                f"* canonical root positions: {g['n_canonical_positions_found']} found in the "
                f"atmosphere, {g['n_canonical_positions']} in scope, {g['n_branches']} branches run"
            )
            A(f"* evaluations: {g['n_evals']} total ({g['branch_evals']} per branch x {g['n_branches']} branches)")
            A(f"* distinct partitions (exact signature, summed over shards): {g['n_distinct_partitions_sum']}")
            A(
                f"* branch rms: min {_fmt(g['branch_rms']['min'])}, "
                f"median {_fmt(g['branch_rms']['median'])}, max {_fmt(g['branch_rms']['max'])}"
            )
            A(
                f"* best branch: root seed {g['best_root_tau_seed']}, final root "
                f"{g['best_root_tau_final']}, rms {_fmt(g['best_rms'])}"
            )
            A(f"* winner tree: `{g['best_tree_file']}`")
            A("")
            for cr in g["coverage_per_run"]:
                cov = cr["coverage"] or {}
                if not cov:
                    continue
                dist = cov.get("rms_distribution", {})
                A(
                    f"  * `{cr['file']}`: branches {cov.get('n_branches_tried')}"
                    f"/{cov.get('n_branches_planned')}, skipped {cov.get('skip_reasons')}, "
                    f"evals {cov.get('n_evals_total')} of {cov.get('branch_evals_budget_total')} planned, "
                    f"partitions {cov.get('n_distinct_partitions')} distinct of "
                    f"{cov.get('n_partitions_evaluated')}, rms min {_fmt(dist.get('min'))} "
                    f"median {_fmt(dist.get('median'))} max {_fmt(dist.get('max'))}, "
                    f"best root {cov.get('best_root_tau')}, elapsed {cr.get('elapsed')} s"
                )
            A("")
    (HERE / "root_complete.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-score-controls", action="store_true", help="skip re-scoring the staged controls")
    args = ap.parse_args()
    out = build(score_controls=not args.no_score_controls)
    text = markdown(out)
    print(text)
    print(f"\nwrote {HERE / 'root_complete.json'} and {HERE / 'root_complete.md'}")


if __name__ == "__main__":
    main()
