"""Study A: coordinates + exact space counts (read-only on the repo).

Part 1  per-model sub-bin geometry (n, distinct tau/lambda coords, spacing, canonical classes)
Part 2  combinatorics: axis-labeled guillotine shapes (k=2..5), exact 1-D chain counts
        (score-class and partition-class), product-formula bounds for all shapes, and
        enumeration-cost estimates.

Writes A_counts.json.  Run from the repo root:  PYTHONPATH=. uv run python A_counts.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402

TWIN = (-0.63, 7.0)
LWIN = (3.0, 5.0)
MIN_GAP_TAU = 0.15
MIN_GAP_LAM = 0.10
MODELS = ["mean_atmosphere_group_05.dat", "mean_atmosphere_group_06.dat", "G2_1D.dat"]
OUT = {}


def load_coords(model):
    """All arrays needed for the canonical-class analysis (needs a precompute)."""
    inv = qc.precompute(model)
    x = np.asarray(inv["bin_x_all"], float)
    y = np.asarray(inv["bin_y_all"], float)
    tau_ross = np.asarray(inv["tau_ross"], float)
    inp = (y >= TWIN[0]) & (y < TWIN[1]) & (x >= LWIN[0]) & (x < LWIN[1])
    tau_full = np.concatenate(([0.0], tau_ross))
    with np.errstate(divide="ignore"):
        thr = -np.log10(tau_full)
    thr = np.sort(np.unique(thr[np.isfinite(thr)]))
    thr_win = thr[(thr > TWIN[0]) & (thr < TWIN[1])]
    xw = np.sort(np.unique(x[inp]))
    yw = np.sort(np.unique(y[inp]))
    return dict(
        x=x,
        y=y,
        inp=inp,
        tau_ross=tau_ross,
        xw=xw,
        yw=yw,
        thr_win=thr_win,
        clamped_top=float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2)),
    )


def spacing_stats(v):
    d = np.diff(np.asarray(v, float))
    d = d[d > 0]
    if d.size == 0:
        return None
    return dict(
        n=len(v),
        min=float(d.min()),
        p10=float(np.percentile(d, 10)),
        median=float(np.median(d)),
        p90=float(np.percentile(d, 90)),
        max=float(d.max()),
    )


def canonical_positions(vals, lo, hi, mg):
    """Midpoints of consecutive canonical classes inside (lo+mg, hi-mg)."""
    vals = sorted(float(v) for v in vals if lo <= v <= hi)
    pos = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
    return [p for p in pos if lo + mg + 1e-12 < p < hi - mg - 1e-12]


def count_1d(pos, mg, data_vals, n_cuts):
    """Exact count of n_cuts canonical positions p1<..<pm with spacing >= mg and every open
    interval (window_lo, p1), (p1,p2), ..., (pm, window_hi) containing >= 1 data value.

    pos: sorted canonical positions; data_vals: sorted in-window data coordinates."""
    m = n_cuts
    if m == 0:
        return 1
    n = len(pos)
    dv = np.asarray(data_vals, float)

    # non-empty check via index ranges: interval (a,b) non-empty iff a data value in (a,b)
    def nonempty(a, b):
        i = np.searchsorted(dv, a, side="right")
        return i < dv.size and dv[i] < b

    # DP over (last cut index, cuts used); precompute for each i the predecessors j with spacing ok
    pref = []
    for i in range(n):
        j0 = int(np.searchsorted(np.asarray(pos), pos[i] - mg, side="right"))
        pref.append(j0)
    # dp[i][k] = #valid ways ending with cut at pos[i] using k cuts
    dp = [[0] * (m + 1) for _ in range(n)]
    for i in range(n):
        if nonempty(TWIN[0], pos[i]):
            dp[i][1] = 1
    for k in range(2, m + 1):
        for i in range(n):
            # sum dp[j][k-1] for j < pref[i] (spacing) and interval (pos[j], pos[i]) non-empty
            s = 0
            for j in range(pref[i]):
                if dp[j][k - 1] and nonempty(pos[j], pos[i]):
                    s += dp[j][k - 1]
            dp[i][k] = s
    tot = 0
    for i in range(n):
        if dp[i][m] and nonempty(pos[i], TWIN[1]):
            tot += dp[i][m]
    return tot


def main():
    # ---------------- Part 1: coordinates ----------------
    OUT["models"] = {}
    geo = {}
    for model in MODELS:
        g = load_coords(model)
        geo[model] = g
        inp = g["inp"]
        rec = dict(
            n_subbins=int(g["x"].size),
            n_distinct_x=int(np.unique(g["x"]).size),
            n_distinct_y=int(np.unique(g["y"]).size),
            x_range=[float(g["x"].min()), float(g["x"].max())],
            y_range=[float(g["y"].min()), float(g["y"].max())],
            n_in_window=int(inp.sum()),
            n_distinct_x_win=int(g["xw"].size),
            n_distinct_y_win=int(g["yw"].size),
            n_levels=int(np.asarray(g["tau_ross"]).size) + 1,
            n_thr_win=int(g["thr_win"].size),
            clamped_top=g["clamped_top"],
            spacing_x_win=spacing_stats(g["xw"]),
            spacing_y_win=spacing_stats(g["yw"]),
            spacing_thr_win=spacing_stats(g["thr_win"]),
        )
        merged = np.sort(np.unique(np.concatenate([g["yw"], g["thr_win"]])))
        extra = sorted(set(g["thr_win"].tolist()) - set(g["yw"].tolist()))
        rec["n_thr_not_in_y"] = len(extra)  # position classes that are NOT membership classes
        rec["thr_not_in_y"] = [float(v) for v in extra[:20]]
        rec["n_merged_tau_classes"] = int(merged.size)
        rec["spacing_merged_tau"] = spacing_stats(merged)
        rec["n_canon_pos_tau"] = len(canonical_positions(merged, TWIN[0], TWIN[1], MIN_GAP_TAU))
        rec["n_canon_pos_lam"] = len(canonical_positions(g["xw"], LWIN[0], LWIN[1], MIN_GAP_LAM))
        rec["n_canon_pos_tau_data_only"] = len(canonical_positions(g["yw"], TWIN[0], TWIN[1], MIN_GAP_TAU))
        OUT["models"][model] = rec
        print(f"[coords] {model}: {json.dumps(rec)}", flush=True)
        g["merged"] = merged
        # free the heavy caches before the next model (16 GB box, campaign running)
        qc._INV_CACHE.clear()
        gc.collect()

    # ---------------- Part 2: space counts ----------------
    def catalan(n):
        return math.comb(2 * n, n) // (n + 1)

    shapes = {
        k: dict(n_shapes=catalan(k - 1), n_labelings=2 ** (k - 1), n_labeled_trees=catalan(k - 1) * 2 ** (k - 1))
        for k in range(2, 6)
    }
    OUT["shapes"] = dict(per_k=shapes, total=sum(s["n_labeled_trees"] for s in shapes.values()))

    counts = {}
    for model in MODELS:
        g = geo[model]
        merged = g["merged"]
        pos_tau = canonical_positions(merged, TWIN[0], TWIN[1], MIN_GAP_TAU)
        pos_lam = canonical_positions(g["xw"], LWIN[0], LWIN[1], MIN_GAP_LAM)
        pos_tau_data = canonical_positions(g["yw"], TWIN[0], TWIN[1], MIN_GAP_TAU)
        c = dict(
            n_pos_tau=len(pos_tau),
            n_pos_lam=len(pos_lam),
            n_pos_tau_data=len(pos_tau_data),
            tau_only={},
            lam_only={},
            tau_only_data={},
            tau_only_pure={},
        )
        for k in range(2, 6):
            c["tau_only"][k] = count_1d(pos_tau, MIN_GAP_TAU, g["yw"], k - 1)
            c["tau_only_data"][k] = count_1d(pos_tau_data, MIN_GAP_TAU, g["yw"], k - 1)
            c["tau_only_pure"][k] = math.comb(int(g["yw"].size) - 1, k - 1)  # data-gap partitions
            c["lam_only"][k] = count_1d(pos_lam, MIN_GAP_LAM, g["xw"], k - 1)
        # product-formula upper bound per shape family (each internal node free over the global
        # canonical sets; over-counts because nested rects contain fewer classes)
        fam = {}
        for k in range(2, 6):
            t = shapes[k]["n_labeled_trees"]
            fam[k] = t * (len(pos_tau) + len(pos_lam)) ** (k - 1)
        c["product_upper_bound_all_shapes"] = fam
        c["total_product_upper_bound"] = sum(fam.values())
        counts[model] = c
        print(f"[counts] {model}: {json.dumps(c)}", flush=True)
    OUT["counts"] = counts

    # ---------------- Part 3: enumerability verdict numbers ----------------
    g5 = geo[MODELS[0]]
    n_tau = len(canonical_positions(g5["merged"], TWIN[0], TWIN[1], MIN_GAP_TAU))
    n_lam = len(canonical_positions(g5["xw"], LWIN[0], LWIN[1], MIN_GAP_LAM))
    OUT["cost"] = dict(
        n_tau_pos=n_tau,
        n_lam_pos=n_lam,
        single_cut_certificate_evals_5leaf=2 * n_tau + 2 * n_lam,
        tau_only_5leaf_evals=counts[MODELS[0]]["tau_only"][5],
        s_per_eval=0.4,
    )
    OUT["cost"]["single_cut_certificate_hours"] = (2 * n_tau + 2 * n_lam) * 0.4 / 3600.0
    OUT["cost"]["tau_only_5leaf_years"] = counts[MODELS[0]]["tau_only"][5] * 0.4 / 3600.0 / 24 / 365.25

    with open(os.path.join(TMP, "A_counts.json"), "w") as fh:
        json.dump(OUT, fh, indent=1)
    print("[done] wrote A_counts.json", flush=True)


if __name__ == "__main__":
    main()
