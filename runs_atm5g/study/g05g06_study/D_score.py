"""Study C / phase D: score the COMPLETE <=5-leaf guillotine family over an explicit candidate
set, on one atmosphere, in a single warm process.

- precompute(model) once (warms the RTE reference),
- map the candidate cut VALUES to gap indices of that model's interior sub-bin coordinates,
- enumerate every axis-labeled guillotine tree with <=5 leaves over those gaps,
- dedupe by induced partition signature (sorted leaf-rect set in gap space),
- print the family size BEFORE scoring,
- score every unique partition via qrad_core.score_binning(..., binning_tree=...),
- keep n_empty==0 entries, report best, rank the known campaign trees within the family.

Usage (from repo root, PYTHONPATH=.):
  uv run python D_score.py --model mean_atmosphere_group_05.dat --tag g05
"""

import argparse
import json
import os
import pickle
import sys
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402

WINDOW_TAU = [-0.63, 7.0]
WINDOW_LAM = [3.0, 5.0]

DEFAULT_TAU_VALS = "0.35,0.9,0.95,1.87,2.1,4.07,4.37"
DEFAULT_LAM_VALS = "3.82"


def leaf_rects(node, rect):
    """Leaf rectangle set (sorted tuple) of a gap-space tree node."""
    out = []
    stack = [(node, rect)]
    while stack:
        n, r = stack.pop()
        if n[0] == "L":
            out.append(r)
            continue
        axis, g, lo, hi = n
        t0, t1, l0, l1 = r
        if axis == "tau":
            stack.append((lo, (t0, g, l0, l1)))
            stack.append((hi, (g, t1, l0, l1)))
        else:
            stack.append((lo, (t0, t1, l0, g)))
            stack.append((hi, (t0, t1, g, l1)))
    return tuple(sorted(out))


def gen_trees(t0, t1, l0, l1, n, gt, gl):
    """Yield every axis-labeled guillotine tree with exactly n leaves (gap-space node tuples)."""
    if n == 1:
        yield ("L",)
        return
    for g in gt:
        if t0 < g < t1:
            for k in range(1, n):
                for lo in gen_trees(t0, g, l0, l1, k, gt, gl):
                    for hi in gen_trees(g, t1, l0, l1, n - k, gt, gl):
                        yield ("tau", g, lo, hi)
    for g in gl:
        if l0 < g < l1:
            for k in range(1, n):
                for lo in gen_trees(t0, t1, l0, g, k, gt, gl):
                    for hi in gen_trees(t0, t1, g, l1, n - k, gt, gl):
                        yield ("lam", g, lo, hi)


def tree_leaf_rects_data(tree, grid_map):
    """Leaf rects of a campaign-tree JSON in gap space (for identifying it in the family)."""
    tlo, thi = tree["window_tau"]
    llo, lhi = tree["window_lam"]
    xmap, ymap = grid_map
    out = []
    stack = [(tree["root"], (tlo, thi, llo, lhi))]
    while stack:
        n, r = stack.pop()
        if n.get("leaf", False) or "axis" not in n:
            out.append(r)
            continue
        at = float(n["at"])
        t0, t1, l0, l1 = r
        if n["axis"] == "tau":
            stack.append((n["lo"], (t0, at, l0, l1)))
            stack.append((n["hi"], (at, t1, l0, l1)))
        else:
            stack.append((n["lo"], (t0, t1, l0, at)))
            stack.append((n["hi"], (t0, t1, at, l1)))
    return tuple(
        sorted(
            (
                int(np.searchsorted(ymap, r[0])),
                int(np.searchsorted(ymap, r[1])),
                int(np.searchsorted(xmap, r[2])),
                int(np.searchsorted(xmap, r[3])),
            )
            for r in out
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tau-vals", default=DEFAULT_TAU_VALS)
    ap.add_argument("--lam-vals", default=DEFAULT_LAM_VALS)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-seconds", type=float, default=900.0)
    args = ap.parse_args()

    tau_vals = sorted({float(v) for v in args.tau_vals.split(",")})
    lam_vals = sorted({float(v) for v in args.lam_vals.split(",")})

    t0 = time.perf_counter()
    inv = qc.precompute(args.model)
    print(f"[D:{args.tag}] precompute {time.perf_counter() - t0:.1f}s", flush=True)

    x = np.asarray(inv["bin_x_all"], dtype=np.float64)
    y = np.asarray(inv["bin_y_all"], dtype=np.float64)
    keep = (x >= WINDOW_LAM[0]) & (x < WINDOW_LAM[1]) & (y >= WINDOW_TAU[0]) & (y < WINDOW_TAU[1])
    vx = np.unique(x[keep])
    vy = np.unique(y[keep])
    Mx, My = int(vx.size), int(vy.size)

    gt = sorted({int(np.searchsorted(vy, v)) for v in tau_vals})
    gt = [g for g in gt if 0 < g < My]
    gl = sorted({int(np.searchsorted(vx, v)) for v in lam_vals})
    gl = [g for g in gl if 0 < g < Mx]
    print(f"[D:{args.tag}] model={args.model} interior={int(keep.sum())} distinct x={Mx} y={My}", flush=True)
    print(f"[D:{args.tag}] candidates tau={tau_vals} -> gaps {gt}", flush=True)
    print(f"[D:{args.tag}] candidates lam={lam_vals} -> gaps {gl}", flush=True)

    W = (0, My, 0, Mx)
    fam = {}
    n_trees = 0
    for n in range(1, 6):
        cnt = 0
        for tr in gen_trees(*W, n, gt, gl):
            cnt += 1
            key = leaf_rects(tr, W)
            if key not in fam:
                fam[key] = tr
        n_trees += cnt
        print(f"[D:{args.tag}]   exactly {n} leaves: {cnt} trees", flush=True)
    print(
        f"[D:{args.tag}] FAMILY SIZE: {len(fam)} distinct partitions (from {n_trees} trees) "
        f"-> enumeration {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    def concrete(node):
        if node[0] == "L":
            return {"leaf": True}
        axis, g, lo, hi = node
        grid = vy if axis == "tau" else vx
        at = 0.5 * (float(grid[g - 1]) + float(grid[g]))
        return {"axis": axis, "at": at, "lo": concrete(lo), "hi": concrete(hi)}

    results = []
    t_score = time.perf_counter()
    pruned_report = 0
    for i, (key, tr) in enumerate(fam.items()):
        tree = {"window_tau": list(WINDOW_TAU), "window_lam": list(WINDOW_LAM), "root": concrete(tr)}
        r = qc.score_binning(None, None, None, args.model, binning_tree=tree)
        results.append({"key": key, "rms": r["rms"], "n_empty": r["n_empty"], "n_groups": r["n_groups"], "tree": tree})
        if r["n_empty"] > 0:
            pruned_report += 1
        if (i + 1) % 200 == 0:
            el = time.perf_counter() - t_score
            best = min(x2["rms"] for x2 in results if x2["n_empty"] == 0)
            print(
                f"[D:{args.tag}] {i + 1}/{len(fam)} scored  {el:6.1f}s  ({el / (i + 1):.2f}s/eval)  "
                f"best_clean={best:.4e}",
                flush=True,
            )
        if time.perf_counter() - t_score > args.max_seconds:
            print(f"[D:{args.tag}] STOP: budget {args.max_seconds:.0f}s reached after {i + 1} evals", flush=True)
            break

    el = time.perf_counter() - t_score
    clean = [r2 for r2 in results if r2["n_empty"] == 0]
    print(
        f"[D:{args.tag}] scored {len(results)} partitions in {el:.1f}s ({el / max(len(results), 1):.3f}s/eval); "
        f"clean(n_empty==0)={len(clean)}; excluded empty={pruned_report}",
        flush=True,
    )

    clean_sorted = sorted(clean, key=lambda r2: r2["rms"])
    if clean_sorted:
        b = clean_sorted[0]
        print(f"[D:{args.tag}] BEST rms={b['rms']:.4e} n_groups={b['n_groups']} rects={b['key']}", flush=True)
    all_sorted = sorted(results, key=lambda r2: r2["rms"])
    print(
        f"[D:{args.tag}] best incl. n_empty>0: {all_sorted[0]['rms']:.4e} (n_empty={all_sorted[0]['n_empty']})",
        flush=True,
    )

    # rank known campaign trees (if their window matches)
    known = {
        "g05_s0_staged": "trees/atm5g/mean_atmosphere_group_05_s0.json",
        "g05_warmstart": "trees/atm5g/mean_atmosphere_group_05_warmstart.json",
        "g06_s0": "trees/atm5g/mean_atmosphere_group_06_s0.json",
        "g06_s1": "trees/atm5g/mean_atmosphere_group_06_s1.json",
        "G2_1D_s0": "trees/atm5g/G2_1D_s0.json",
    }
    ranks = {}
    for name, path in known.items():
        with open(path) as fh:
            tjson = json.load(fh)
        if tuple(tjson["window_tau"]) != tuple(WINDOW_TAU) or tuple(tjson["window_lam"]) != tuple(WINDOW_LAM):
            continue
        key = tree_leaf_rects_data(tjson, (vx, vy))
        present = [r2 for r2 in results if r2["key"] == key]
        rank = None
        if present:
            rank = 1 + sum(1 for r2 in clean if r2["rms"] < present[0]["rms"] - 1e-12)
        ranks[name] = {
            "in_family": bool(present),
            "rms_here": present[0]["rms"] if present else None,
            "n_empty": present[0]["n_empty"] if present else None,
            "rank_clean": rank,
        }
        print(
            f"[D:{args.tag}] known {name}: in_family={bool(present)} "
            f"rms={present[0]['rms'] if present else float('nan'):.4e} rank_clean={rank}",
            flush=True,
        )

    out = {
        "model": args.model,
        "tau_vals": tau_vals,
        "lam_vals": lam_vals,
        "gt": gt,
        "gl": gl,
        "family_size": len(fam),
        "n_trees": n_trees,
        "n_scored": len(results),
        "secs": el,
        "results": results,
        "known": ranks,
    }
    out_path = os.path.join(TMP, f"D_{args.tag}.pkl")
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    print(f"[D:{args.tag}] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
