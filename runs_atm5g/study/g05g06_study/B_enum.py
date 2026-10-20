"""Study C / phase B: enumerate distinct guillotine tilings (<= max-leaves) from candidate
cut positions, canonicalized in gap space of the interior sub-bin coordinates.

Modes:
  treecount  - exact count of axis-labeled trees with multiplicity (fast, multiplication DP)
  sets       - exact count of DISTINCT rect-set partitions (set DP; heavier)
  dump       - like `sets`, writes family to pickle (list of frozenset-of-rect tuples)

Candidate positions: distinct tau/lam cut values used in trees/atm5g/*.json + trees/best_436.json
+ trees/k4_cap5_best.json, mapped to gap indices by bisect over the sorted unique interior
sub-bin coordinates (the membership convention of tausort.assign_tree: coord < at -> lo).

Usage (from repo root, PYTHONPATH=.):
  uv run python B_enum.py --mode treecount
  uv run python B_enum.py --mode sets --max-leaves 5 --limit 2000000
  uv run python B_enum.py --mode dump  --max-leaves 5 --out family_full.pkl
"""

import argparse
import bisect
import functools
import glob
import json
import os
import pickle
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
TREE_GLOBS = [
    "trees/atm5g/*.json",
    "trees/best_436.json",
    "trees/k4_cap5_best.json",
]
WINDOW_TAU = (-0.63, 7.0)
WINDOW_LAM = (3.0, 5.0)


def collect_cuts():
    tau, lam = set(), set()
    files = []
    for g in TREE_GLOBS:
        files += sorted(glob.glob(os.path.join(REPO, g)))
    for p in files:
        with open(p) as fh:
            d = json.load(fh)
        if tuple(d["window_tau"]) != WINDOW_TAU or tuple(d["window_lam"]) != WINDOW_LAM:
            print(f"WARN: {p} has window {d['window_tau']} x {d['window_lam']}", flush=True)
        stack = [d["root"]]
        while stack:
            n = stack.pop()
            if n.get("leaf", False) or "axis" not in n:
                continue
            (tau if n["axis"] == "tau" else lam).add(round(float(n["at"]), 6))
            stack += [n["lo"], n["hi"]]
    return sorted(tau), sorted(lam), len(files)


def cluster(vals, tol):
    """Greedy 1D cluster of sorted values: new cluster when gap > tol. Representative = mean."""
    if tol <= 0:
        return [[v] for v in vals]
    out, cur = [], [vals[0]]
    for v in vals[1:]:
        if v - cur[-1] <= tol:
            cur.append(v)
        else:
            out.append(cur)
            cur = [v]
    out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["treecount", "sets", "dump"], default="treecount")
    ap.add_argument("--max-leaves", type=int, default=5)
    ap.add_argument("--tol-tau", type=float, default=0.0)
    ap.add_argument("--tol-lam", type=float, default=0.0)
    ap.add_argument("--out", default=os.path.join(TMP, "family.pkl"))
    ap.add_argument("--limit", type=int, default=0, help="abort `sets`/`dump` above this many partitions")
    ap.add_argument("--tau-only", action="store_true", help="restrict cuts to the tau axis (debug)")
    ap.add_argument(
        "--tau-vals", default=None, help="explicit comma-separated tau cut values (override tolerance clustering)"
    )
    ap.add_argument(
        "--lam-vals", default=None, help="explicit comma-separated lam cut values (override tolerance clustering)"
    )
    args = ap.parse_args()

    coords = os.path.join(TMP, "g05_coords.npz")
    if not os.path.exists(coords):
        raise SystemExit("run A_prep.py first (g05_coords.npz missing)")
    import numpy as np

    d = np.load(coords)
    x, y = d["x"], d["y"]
    keep = (x >= WINDOW_LAM[0]) & (x < WINDOW_LAM[1]) & (y >= WINDOW_TAU[0]) & (y < WINDOW_TAU[1])
    vx = np.unique(x[keep])  # distinct lambda coords of the 2D-interior sub-bins
    vy = np.unique(y[keep])  # distinct -log10 tau coords of the 2D-interior sub-bins
    Mx, My = int(vx.size), int(vy.size)
    print(f"[B] interior sub-bins: {(np.asarray(x)[keep]).size}, distinct x={Mx}, distinct y={My}", flush=True)

    tau_vals, lam_vals, nfiles = collect_cuts()
    print(f"[B] read {nfiles} trees: {len(tau_vals)} distinct tau cuts, {len(lam_vals)} distinct lam cuts", flush=True)

    def to_gaps(vals, grid, axis):
        if (axis == "tau" and args.tau_vals) or (axis == "lam" and args.lam_vals):
            raw = (args.tau_vals if axis == "tau" else args.lam_vals).split(",")
            reps = sorted({float(v.strip()) for v in raw})
            clusters = [[r] for r in reps]
            n_dropped = len(vals) - len(reps)
            gaps = sorted({int(bisect.bisect_left(grid, r)) for r in reps})
            gaps = [g for g in gaps if 0 < g < len(grid)]
            return gaps, clusters, reps, n_dropped
        clusters = cluster(vals, args.tol_tau if axis == "tau" else args.tol_lam)
        reps = [float(np.mean(c)) for c in clusters]
        gaps = sorted({int(bisect.bisect_left(grid, r)) for r in reps})
        gaps = [g for g in gaps if 0 < g < len(grid)]
        n_dropped = len(vals) - len(clusters)
        return gaps, clusters, reps, n_dropped

    gap_t, cl_t, reps_t, drop_t = to_gaps(tau_vals, vy, "tau")
    gap_l, cl_l, reps_l, drop_l = to_gaps(lam_vals, vx, "lam")
    print(
        f"[B] tol_tau={args.tol_tau} tol_lam={args.tol_lam}: {len(tau_vals)}->{len(cl_t)} tau clusters "
        f"({drop_t} values merged) -> {len(gap_t)} distinct gaps",
        flush=True,
    )
    print(
        f"[B] tol_tau={args.tol_tau} tol_lam={args.tol_lam}: {len(lam_vals)}->{len(cl_l)} lam clusters "
        f"({drop_l} values merged) -> {len(gap_l)} distinct gaps",
        flush=True,
    )
    print(f"[B] tau reps = {[round(r, 4) for r in reps_t]}", flush=True)
    print(f"[B] lam reps = {[round(r, 4) for r in reps_l]}", flush=True)
    if args.tau_only:
        gap_l = []
        print("[B] tau-only mode: lam cuts disabled", flush=True)

    W = (0, My, 0, Mx)

    if args.mode == "treecount":

        def count(t0, t1, l0, l1, n, memo):
            key = (t0, t1, l0, l1, n)
            if key in memo:
                return memo[key]
            if n == 1:
                memo[key] = 1
                return 1
            tot = 0
            for at in gap_t:
                if t0 < at < t1:
                    for k in range(1, n):
                        tot += count(t0, at, l0, l1, k, memo) * count(at, t1, l0, l1, n - k, memo)
            for at in gap_l:
                if l0 < at < l1:
                    for k in range(1, n):
                        tot += count(t0, t1, l0, at, k, memo) * count(t0, t1, at, l1, n - k, memo)
            memo[key] = tot
            return tot

        t0 = time.perf_counter()
        total = 0
        for n in range(1, args.max_leaves + 1):
            c = count(*W, n, {})
            total += c
            print(f"[B] trees with exactly {n} leaves: {c}", flush=True)
        print(f"[B] trees with <= {args.max_leaves} leaves: {total}  ({time.perf_counter() - t0:.1f}s)", flush=True)
        return

    # set-based DP: distinct rect-set partitions

    limit = args.limit if args.limit > 0 else None

    @functools.cache
    def parts(t0, t1, l0, l1, n):
        if n == 1:
            return frozenset({((t0, t1, l0, l1),)})
        out = set()
        for at in gap_t:
            if not (t0 < at < t1):
                continue
            for k in range(1, n):
                A = parts(t0, at, l0, l1, k)
                if not A:
                    continue
                B = parts(at, t1, l0, l1, n - k)
                if not B:
                    continue
                for a in A:
                    for b in B:
                        out.add(tuple(sorted(a + b)))
                if limit and len(out) > limit:
                    raise RuntimeError(f"partition set exceeded limit {limit} at rect {(t0, t1, l0, l1, n)}")
        for at in gap_l:
            if not (l0 < at < l1):
                continue
            for k in range(1, n):
                A = parts(t0, t1, l0, at, k)
                if not A:
                    continue
                B = parts(t0, t1, at, l1, n - k)
                if not B:
                    continue
                for a in A:
                    for b in B:
                        out.add(tuple(sorted(a + b)))
                if limit and len(out) > limit:
                    raise RuntimeError(f"partition set exceeded limit {limit} at rect {(t0, t1, l0, l1, n)}")
        return frozenset(out)

    t0 = time.perf_counter()
    family = set()
    for n in range(1, args.max_leaves + 1):
        pn = parts(*W, n)
        family |= pn
        print(
            f"[B] distinct partitions with exactly {n} leaves: {len(pn)}  (cumulative {len(family)}, "
            f"{time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    print(
        f"[B] FAMILY SIZE (<= {args.max_leaves} leaves): {len(family)}  ({time.perf_counter() - t0:.1f}s)", flush=True
    )

    if args.mode == "dump":
        fam = sorted(tuple(sorted(int(v) for rect in prt for v in rect)) for prt in family)
        with open(args.out, "wb") as fh:
            pickle.dump({"gap_t": gap_t, "gap_l": gap_l, "family": fam, "My": My, "Mx": Mx}, fh)
        print(f"[B] wrote {len(fam)} partitions -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
