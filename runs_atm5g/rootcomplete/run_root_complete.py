"""Root-complete staging: run the root-complete optimizer phase on one atmosphere.

The staged pipeline freezes its root tau cut, so a basin that needs a different root is
unreachable from the staged seed. This driver runs the **root-complete** phase of
`qrad_optimize.py`: every canonical root tau cut of the atmosphere becomes a branch seed
and a reduced, allocation-capable pipeline runs inside each branch with the root never
frozen. The run's coverage report (how many canonical positions exist, how many branches
were tried, how many distinct partitions were evaluated, the eval budget) is written next
to the results.

Results are written **incrementally** (after every branch), so a partial run survives an
interruption. Several atmospheres can run in parallel as background processes:

    uv run python runs_atm5g/rootcomplete/run_root_complete.py --model mean_atmosphere_group_05.dat
    uv run python runs_atm5g/rootcomplete/run_root_complete.py --model G2_1D.dat --branch-evals 400

The control (the staged path, same atmosphere) is the campaign's own run; see
runs_atm5g/paper_v2.json for the per-atmosphere winners.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402
import qrad_optimize as qo  # noqa: E402

WINDOW = (-5.0, 3.0)
TAU_EDGES = [-0.63, 7.0]
LAM_EDGES = [3.0, 5.0]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="atmosphere under models/ (e.g. mean_atmosphere_group_05.dat)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed (the root-complete phase is deterministic)")
    p.add_argument("--branch-evals", type=int, default=400, help="evaluation allowance per branch")
    p.add_argument("--max-branches", type=int, default=0, help="cap the number of branches (0 = all)")
    p.add_argument("--max-groups", type=int, default=5, help="leaf cap of the binning")
    p.add_argument("--alloc", default="grid", choices=["grid", "beam", "both"], help="branch allocation step")
    p.add_argument("--alloc-mirror", action="store_true", help="also try the mirror allocation in the branch grid")
    p.add_argument("--alloc-lam-lo", type=float, default=3.5, help="branch grid: lower lambda bound")
    p.add_argument("--alloc-lam-hi", type=float, default=4.0, help="branch grid: upper lambda bound")
    p.add_argument("--alloc-dlam", type=float, default=0.1, help="branch grid: lambda step")
    p.add_argument("--alloc-tau-lo", type=float, default=0.4, help="branch grid: lower tau bound")
    p.add_argument("--alloc-tau-hi", type=float, default=2.2, help="branch grid: upper tau bound")
    p.add_argument("--alloc-dtau", type=float, default=0.2, help="branch grid: tau step")
    p.add_argument("--n-splits", type=int, default=3, help="opacity segments per group")
    p.add_argument("--split-mode", default="fitted", help="segment placement rule")
    p.add_argument("--rank-mode", default="weighted", help="within-group rank")
    p.add_argument("--smooth-window", type=int, default=15, help="tail-break smoothing window")
    p.add_argument("--min-gap-tau", type=float, default=qo.MIN_GAP_TAU)
    p.add_argument("--min-gap-lam", type=float, default=qo.MIN_GAP_LAM)
    p.add_argument("--position-min", type=float, default=0.0, help="keep only canonical positions >= this")
    p.add_argument("--position-max", type=float, default=0.0, help="keep only canonical positions <= this")
    p.add_argument(
        "--position-stride",
        type=int,
        default=1,
        help="use every N-th canonical root position (1 = all); with --position-offset this "
        "shards one atmosphere's enumeration over several processes",
    )
    p.add_argument("--position-offset", type=int, default=0, help="start the stride at this index")
    p.add_argument("--out", default="", help="output JSON path (default runs_atm5g/rootcomplete/<model>_rc.json)")
    p.add_argument("--tree-out", default="", help="output tree JSON path (default: next to the result JSON)")
    p.add_argument("--control-tree", default="", help="staged control tree to re-score alongside (optional)")
    p.add_argument("--max-seconds", type=float, default=1e9, help="wall-clock cap for the whole run")
    p.add_argument("--tag", default="", help="label stored in the result JSON")
    return p.parse_args(argv)


def cli_invocation(args, model_name):
    """The exact command line that reproduces this run (typer CLI)."""
    parts = [
        "uv run python qrad_optimize.py",
        f"--model {model_name}",
        f"--max-groups {args.max_groups}",
        "--root-complete",
        f"--root-branch-evals {args.branch_evals}",
        f"--root-max-branches {args.max_branches}",
        f"--root-alloc {args.alloc}",
        f"--n-splits {args.n_splits}",
        f"--split-mode {args.split_mode}",
        f"--rank-mode {args.rank_mode}",
        f"--smooth-window {args.smooth_window}",
        f"--seed {args.seed}",
        f"--window-lo {WINDOW[0]}",
        f"--window-hi {WINDOW[1]}",
        f"--max-evals {args.branch_evals * (args.max_branches or 100000)}",
        f"--max-seconds {int(args.max_seconds)}",
    ]
    if args.alloc_mirror:
        parts.append("--root-alloc-mirror")
    parts.append(f"--root-alloc-lam-lo {args.alloc_lam_lo}")
    parts.append(f"--root-alloc-lam-hi {args.alloc_lam_hi}")
    parts.append(f"--root-alloc-dlam {args.alloc_dlam}")
    parts.append(f"--root-alloc-tau-lo {args.alloc_tau_lo}")
    parts.append(f"--root-alloc-tau-hi {args.alloc_tau_hi}")
    parts.append(f"--root-alloc-dtau {args.alloc_dtau}")
    if args.position_min:
        parts.append(f"--root-position-min {args.position_min}")
    if args.position_max:
        parts.append(f"--root-position-max {args.position_max}")
    if args.position_stride > 1:
        parts.append(f"--position-stride {args.position_stride}")
    if args.position_offset:
        parts.append(f"--position-offset {args.position_offset}")
    return " ".join(parts)


def main(argv=None):
    args = parse_args(argv)
    model_name = qc._model_name(args.model)
    report = qc.validate_model_file(qc.MODELS_DIR / model_name)
    if not report["ok"]:
        raise SystemExit(f"model models/{model_name} is not valid: {report['error']}")

    out_path = Path(args.out) if args.out else HERE / f"{model_name.replace('.dat', '')}_rootcomplete.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree_path = Path(args.tree_out) if args.tree_out else out_path.with_name(out_path.stem + "_tree.json")

    print(f"[root-complete] model={model_name} branch_evals={args.branch_evals} alloc={args.alloc}", flush=True)
    t0 = time.perf_counter()
    qc.precompute(model_name)

    inv = qc.inv_for(model_name)
    positions = qo.canonical_tau_positions(
        inv,
        tau_window=(TAU_EDGES[0], TAU_EDGES[-1]),
        lam_window=(LAM_EDGES[0], LAM_EDGES[-1]),
        min_gap=args.min_gap_tau,
    )
    print(f"[root-complete] {len(positions)} canonical root tau positions", flush=True)
    n_positions_found = len(positions)
    # scope: an explicit position range and/or a systematic stride over the canonical list
    sel = list(range(len(positions)))
    if args.position_min:
        sel = [i for i in sel if positions[i] >= args.position_min]
    if args.position_max:
        sel = [i for i in sel if positions[i] <= args.position_max]
    if args.position_stride > 1:
        sel = sel[args.position_offset :: args.position_stride]
    positions = [positions[i] for i in sel]
    print(
        f"[root-complete] {len(positions)} positions in scope (range [{args.position_min}, "
        f"{args.position_max}], stride {args.position_stride}, offset {args.position_offset})",
        flush=True,
    )

    payload = {
        "model": model_name,
        "tag": args.tag,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cli": cli_invocation(args, model_name),
        "args": vars(args),
        "seed": args.seed,
        "window": list(WINDOW),
        "tau_window": list(TAU_EDGES),
        "lam_window": list(LAM_EDGES),
        "n_canonical_positions_found": n_positions_found,
        "canonical_positions": positions,
        "status": "running",
        "branches": [],
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        },
    }

    def _write():
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(out_path)

    _write()

    def _on_branch(row):
        payload["branches"].append(row)
        payload["elapsed"] = round(time.perf_counter() - t0, 1)
        _write()
        print(
            f"  branch {row['index']:3d} root@{row['root_tau_seed']:.4f} "
            f"seed={row['seed_rms']:.4e} -> {row['rms']:.4e} ({row['n_evals']} evals)",
            flush=True,
        )

    result = qo.optimize_qrad(
        TAU_EDGES,
        LAM_EDGES,
        flags=[True],
        model=model_name,
        max_groups=args.max_groups,
        max_evals=10**9,
        max_seconds=args.max_seconds,
        window=WINDOW,
        min_gap_tau=args.min_gap_tau,
        min_gap_lam=args.min_gap_lam,
        n_splits=args.n_splits,
        split_mode=args.split_mode,
        rank_mode=args.rank_mode,
        smooth_window=args.smooth_window,
        seed=args.seed,
        root_complete=True,
        root_branch_evals=args.branch_evals,
        root_max_branches=args.max_branches,
        root_alloc=args.alloc,
        root_alloc_mirror=args.alloc_mirror,
        root_alloc_lam_lo=args.alloc_lam_lo,
        root_alloc_lam_hi=args.alloc_lam_hi,
        root_alloc_dlam=args.alloc_dlam,
        root_alloc_tau_lo=args.alloc_tau_lo,
        root_alloc_tau_hi=args.alloc_tau_hi,
        root_alloc_dtau=args.alloc_dtau,
        root_positions=positions,
        root_position_min=None,
        root_position_max=None,
        root_on_branch=_on_branch,
        on_progress=lambda tag, value, groups, n: print(
            f"    [{n:6d}] {tag:12s} rms={value:.4e} g={groups}", flush=True
        ),
    )

    payload["status"] = "done"
    payload["result"] = {
        "rms": result["rms"],
        "rms0": result["rms0"],
        "n_evals": result["n_evals"],
        "n_leaves": result["n_leaves"],
        "n_empty": result["n_empty"],
        "elapsed": result["elapsed"],
        "stop_reason": result["stop_reason"],
    }
    payload["coverage"] = result["coverage"]
    payload["elapsed"] = round(time.perf_counter() - t0, 1)
    payload["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    qo.save_tree(result["binning_tree"], str(tree_path))
    payload["tree_file"] = str(tree_path.relative_to(REPO)) if tree_path.is_relative_to(REPO) else str(tree_path)

    if args.control_tree:
        ctree = json.loads(Path(args.control_tree).read_text())
        crms = qc.score_binning(
            None, None, None, model_name, binning_tree=ctree, window=WINDOW, smooth_window=args.smooth_window
        )
        payload["control"] = {
            "tree": args.control_tree,
            "rms": float(crms["rms"]),
            "n_evals": None,
            "note": "staged-path control tree, re-scored with the same window/smooth window",
        }
        print(f"[root-complete] control ({args.control_tree}) rms={crms['rms']:.4e}", flush=True)

    _write()
    print(
        f"[root-complete] DONE best rms={result['rms']:.4e} in {result['n_evals']} evals "
        f"({payload['elapsed']}s) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
