"""Study C / phase H: complete 1-hop neighborhood of a base tree over ALL campaign candidate
cut values, on one model.

For every internal node of the base tree (axis + current cut) and every campaign candidate value
on the same axis (mapped to its gap), build the modified tree (the cut must stay strictly inside
its node's rectangle) and score it. This probes the positions DROPPED by the mini-exhaustive grid,
one cut at a time.

Usage (from repo root, PYTHONPATH=.):
  uv run python H_hop.py mean_atmosphere_group_05.dat trees/atm5g/mean_atmosphere_group_05_warmstart.json
"""

import copy
import glob
import json
import os
import sys
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402

WINDOW_TAU = (-0.63, 7.0)
WINDOW_LAM = (3.0, 5.0)


def collect_cut_values():
    tau, lam = set(), set()
    for p in sorted(glob.glob("trees/atm5g/*.json")) + ["trees/best_436.json", "trees/k4_cap5_best.json"]:
        with open(p) as fh:
            d = json.load(fh)
        stack = [d["root"]]
        while stack:
            n = stack.pop()
            if n.get("leaf", False) or "axis" not in n:
                continue
            (tau if n["axis"] == "tau" else lam).add(round(float(n["at"]), 6))
            stack += [n["lo"], n["hi"]]
    return sorted(tau), sorted(lam)


def internal_nodes(root):
    """List of (node, t_lo, t_hi, l_lo, l_hi) for each internal node (data-coord rect)."""
    out = []
    stack = [(root, (*WINDOW_TAU, *WINDOW_LAM))]
    while stack:
        n, r = stack.pop()
        if n.get("leaf", False) or "axis" not in n:
            continue
        out.append((n, r))
        at = float(n["at"])
        t0, t1, l0, l1 = r
        if n["axis"] == "tau":
            stack.append((n["lo"], (t0, at, l0, l1)))
            stack.append((n["hi"], (at, t1, l0, l1)))
        else:
            stack.append((n["lo"], (t0, t1, l0, at)))
            stack.append((n["hi"], (t0, t1, at, l1)))
    return out


model = sys.argv[1]
base_path = sys.argv[2]
with open(base_path) as fh:
    base = json.load(fh)

inv = qc.precompute(model)
x = np.asarray(inv["bin_x_all"], dtype=np.float64)
y = np.asarray(inv["bin_y_all"], dtype=np.float64)
keep = (x >= WINDOW_LAM[0]) & (x < WINDOW_LAM[1]) & (y >= WINDOW_TAU[0]) & (y < WINDOW_TAU[1])
vx = np.unique(x[keep])
vy = np.unique(y[keep])
tau_vals, lam_vals = collect_cut_values()

res0 = qc.score_binning(None, None, None, model, binning_tree=base)
print(f"[H] {model} base={base_path} rms={res0['rms']:.6e} n_empty={res0['n_empty']}", flush=True)

rows = []
t0 = time.perf_counter()
for i, (node, rect) in enumerate(internal_nodes(base["root"])):
    axis = node["axis"]
    grid = vy if axis == "tau" else vx
    vals = tau_vals if axis == "tau" else lam_vals
    t0r, t1r, l0r, l1r = rect
    lo_lim, hi_lim = (t0r, t1r) if axis == "tau" else (l0r, l1r)
    seen_gaps = set()
    for v in vals:
        if v <= lo_lim or v >= hi_lim:
            continue
        g = int(np.searchsorted(grid, v))
        if g in seen_gaps:  # same gap as another candidate -> identical split
            continue
        seen_gaps.add(g)
        trial = copy.deepcopy(base)
        tnodes = internal_nodes(trial["root"])
        tnodes[i][0]["at"] = v
        r = qc.score_binning(None, None, None, model, binning_tree=trial)
        rows.append((r["rms"], r["n_empty"], axis, node["at"], v, i))
rows.sort()
el = time.perf_counter() - t0
print(f"[H] {len(rows)} one-cut moves scored in {el:.1f}s ({el / max(len(rows), 1):.2f}s/eval)", flush=True)
improved = [r for r in rows if r[0] < res0["rms"] - 1e-12]
print(f"[H] improvements over base: {len(improved)}", flush=True)
for rms, ne, axis, at0, v, i in rows[:8]:
    print(f"[H]   rms={rms:.6e} n_empty={ne} node{i} {axis}: {at0} -> {v}", flush=True)
