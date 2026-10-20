#!/usr/bin/env python3
"""Regression check: the n_splits=3 path must reproduce the released reference values.

The N-segment generalization of the opacity split (A2) must leave the historical
3-segment behaviour untouched.  This script re-scores, with the current code,
every value the paper quotes from the 3-segment pipeline and compares it with
the released reference:

* `runs_atm5g/paper_v2.json`   — the 51 released trees (native-model rms) and the
  per-atmosphere winners;
* `runs_atm5g/baselines/baseline_bins.json` — the published / hand-made
  configurations (classic 8-group tau ladder, the same ladder with the
  wavelength cut, the C-code reference tables) and the optimized cap ladder.

Every comparison is exact (bit-for-bit on the rms), because the pipeline is
deterministic: any difference means the split rule changed.

Usage:
    uv run python runs_atm5g/bandsplit/verify_split_identity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import qrad_core  # noqa: E402

WINDOW = (-5.0, 3.0)
SMOOTH = 15
N_SPLITS = 3


def _score(tree, model):
    return qrad_core.score_binning(
        None,
        None,
        None,
        model,
        binning_tree=tree,
        n_splits=N_SPLITS,
        window=WINDOW,
        smooth_window=SMOOTH,
    )


def check_paper_v2(verbose=True):
    path = REPO / "runs_atm5g" / "paper_v2.json"
    with open(path) as fh:
        data = json.load(fh)
    rows = []
    for entry in data["trees"]:
        rel = entry["file"]
        tree_path = REPO / rel
        if not tree_path.exists():
            continue
        model = entry["model"]
        # "before" is the score of the archived (pre-release) tree,
        # "after" the score of its root-released counterpart.
        with open(tree_path) as fh:
            tree = json.load(fh)
        r = _score(tree, model)
        ref = float(entry["before"])
        ok = r["rms"] == ref
        rows.append((f"{rel} (before)", model, ref, r["rms"], ok))
        if verbose and not ok:
            print(f"  MISMATCH {rel} (before) on {model}: ref={ref!r} got={r['rms']!r}")

        stem = rel.replace("/", "__").removesuffix(".json")
        released = REPO / "runs_atm5g" / "released_trees" / f"{stem}.json"
        if not released.exists():
            released = REPO / "trees" / "released" / f"{stem}.json"
        if released.exists():
            with open(released) as fh:
                rel_tree = json.load(fh)
            rr = _score(rel_tree, model)
            ref = float(entry["after"])
            ok = rr["rms"] == ref
            rows.append((f"{rel} (after)", model, ref, rr["rms"], ok))
            if verbose and not ok:
                print(f"  MISMATCH {rel} (after) on {model}: ref={ref!r} got={rr['rms']!r}")
    # per-atmosphere winners (scored on their own atmosphere)
    for atm, win in data["winners"].items():
        rel = win["tree"]
        stem = rel.replace("/", "__").removesuffix(".json")
        released = REPO / "runs_atm5g" / "released_trees" / f"{stem}.json"
        if not released.exists():
            released = REPO / "trees" / "released" / f"{stem}.json"
        if not released.exists():
            continue
        with open(released) as fh:
            tree = json.load(fh)
        r = _score(tree, f"{atm}.dat")
        ok = r["rms"] == float(win["rms"])
        rows.append((f"winner {atm}", f"{atm}.dat", float(win["rms"]), r["rms"], ok))
        if verbose and not ok:
            print(f"  MISMATCH winner {atm}: ref={win['rms']!r} got={r['rms']!r}")
    return rows


def check_baselines(verbose=True):
    path = REPO / "runs_atm5g" / "baselines" / "baseline_bins.json"
    with open(path) as fh:
        data = json.load(fh)
    rows = []
    for section in ("published", "optimized"):
        for entry in data.get(section, []):
            tree = entry.get("tree")
            if tree is None:
                continue
            for model, sc in (entry.get("scores") or {}).items():
                r = _score(tree, model)
                ref = float(sc["rms"])
                ok = r["rms"] == ref
                rows.append((f"{section}:{entry['key']}", model, ref, r["rms"], ok))
                if verbose and not ok:
                    print(f"  MISMATCH {section}:{entry['key']} on {model}: ref={ref!r} got={r['rms']!r}")
    return rows


def main() -> int:
    print("[verify] scoring the released reference values with n_splits=3 ...", flush=True)
    qrad_core.precompute("G2_1D.dat")
    rows = check_paper_v2() + check_baselines()
    bad = [r for r in rows if not r[4]]
    print(f"[verify] {len(rows) - len(bad)}/{len(rows)} reference values reproduced exactly", flush=True)
    if bad:
        print("[verify] FAILED:", flush=True)
        for rel, model, ref, got, _ in bad:
            print(f"  {rel} on {model}: ref={ref!r} got={got!r}", flush=True)
        return 1
    print("[verify] OK — the 3-segment path is unchanged", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
