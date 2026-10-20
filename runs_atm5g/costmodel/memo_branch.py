#!/usr/bin/env python
"""Run one root-complete branch with and without the band-table memo, and compare.

The sweep measurements in `profile_eval.py` isolate the memo on single-cut moves.
This script measures it where it would actually be used: inside a real root branch
of the root-complete staging (allocation grid -> position polish -> topology search
-> polish), where the search visits a mix of whole-tree changes and single-cut
moves.

Both runs use the same seed, so they explore the same branch and must end on the
same tree with the same residual; only the wall clock differs.

    uv run python runs_atm5g/costmodel/memo_branch.py --branch-evals 220
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "runs_atm5g" / "costmodel"))

from band_table_memo import BandTableMemo, install_memo, uninstall_memo  # noqa: E402

import qrad_core  # noqa: E402
import qrad_optimize as qo  # noqa: E402


def run_branch(args, use_memo: bool) -> dict:
    memo = BandTableMemo()
    original = install_memo(memo) if use_memo else None
    rms_sequence: list[float] = []

    def on_eval(_n_evals, _cost, raw):
        rms_sequence.append(float(raw["rms"]))

    try:
        t0 = time.perf_counter()
        res = qo.optimize_qrad(
            [-0.63, 7.0],
            [3.0, 5.0],
            model=args.model,
            max_groups=args.max_groups,
            n_splits=3,
            smooth_window=15,
            seed=args.seed,
            window=(-5.0, 3.0),
            root_complete=True,
            root_branch_evals=args.branch_evals,
            root_max_branches=1,
            root_alloc="grid",
            on_eval=on_eval,
        )
        wall = time.perf_counter() - t0
    finally:
        if original is not None:
            uninstall_memo(original)
    return {
        "memo": use_memo,
        "wall_seconds": wall,
        "rms": res.get("rms"),
        "evals": res.get("n_evals"),
        "n_leaves": res.get("n_leaves"),
        "history": res.get("history"),
        "rms_sequence": rms_sequence,
        "cache_hits": memo.hits,
        "cache_misses": memo.misses,
        "cache_mb": memo.cache_bytes / 1e6,
        "tree": res.get("binning_tree"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="G2_1D.dat")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--branch-evals", type=int, default=220)
    ap.add_argument("--max-groups", type=int, default=5)
    ap.add_argument("--out", default=str(REPO / "runs_atm5g" / "costmodel" / "memo_branch.json"))
    args = ap.parse_args()

    qrad_core.precompute(args.model)
    qrad_core.reference(args.model)

    plain = run_branch(args, use_memo=False)
    print(f"plain: {plain['wall_seconds']:.1f} s  rms={plain['rms']}", flush=True)
    memo = run_branch(args, use_memo=True)
    print(
        f"memo:  {memo['wall_seconds']:.1f} s  rms={memo['rms']}  "
        f"hits {memo['cache_hits']} misses {memo['cache_misses']}  cache {memo['cache_mb']:.0f} MB",
        flush=True,
    )
    same_rms = plain["rms"] == memo["rms"]
    same_history = plain["history"] == memo["history"]
    same_tree = json.dumps(plain["tree"], sort_keys=True) == json.dumps(memo["tree"], sort_keys=True)
    same_sequence = plain["rms_sequence"] == memo["rms_sequence"]
    out = {
        "model": args.model,
        "seed": args.seed,
        "branch_evals": args.branch_evals,
        "plain": plain,
        "memo": memo,
        "speedup": plain["wall_seconds"] / memo["wall_seconds"],
        "same_rms": same_rms,
        "same_history": same_history,
        "same_tree": same_tree,
        "same_rms_sequence": same_sequence,
        "n_evaluations_compared": len(plain["rms_sequence"]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"speed-up {out['speedup']:.2f}x, same rms: {same_rms}, same checkpoint history: {same_history}, "
        f"same tree: {same_tree}, same rms on all {len(plain['rms_sequence'])} evaluations: {same_sequence}"
        f" -> {args.out}"
    )


if __name__ == "__main__":
    main()
