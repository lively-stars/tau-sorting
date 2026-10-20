"""Study A: objective-dependence probe on mean_atmosphere_group_05 (read-only on the repo).

Establishes, empirically:
  E1  reproduce known scores (staged winner / g06 tree / warm start)
  E2  canonicalization: moving every cut inside its membership/level-class does not change rms
  E3  same-partition / different-position: moving ONE cut inside a membership class CAN change rms
  E4  one-cut-complete sweep of the root tau cut over ALL canonical classes (the frozen-root issue)
  E5  min_opacity_delta gate: dead at the default 1.0
  E6  band decomposition: a band's Q profile depends only on (its own member set, its i_bot)

Writes A_probe_log.json (+ stdout). Run from the repo root:
  PYTHONPATH=. uv run python <this script>
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
OUT = {}
LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def load(p):
    with open(p) as fh:
        return json.load(fh)


def part_hash(band_index):
    return hashlib.blake2s(np.asarray(band_index, dtype=np.int32).tobytes(), digest_size=8).hexdigest()


def score(tree, **kw):
    t = time.perf_counter()
    r = qc.score_binning(None, None, None, MODEL, binning_tree=tree, **kw)
    return r, time.perf_counter() - t


def leaf_rects(tree):
    """[(tlo,thi,llo,lhi)] in DFS order (same convention as tausort._iter_leaf_rects)."""
    out = []
    wt = tree["window_tau"]
    wl = tree["window_lam"]
    rect0 = (float(wt[0]), float(wt[1]), float(wl[0]), float(wl[1]))

    def rec(node, rect):
        if node.get("leaf", False) or "axis" not in node:
            out.append(rect)
            return
        tlo, thi, llo, lhi = rect
        at = float(node["at"])
        if node["axis"] == "tau":
            rec(node["lo"], (tlo, at, llo, lhi))
            rec(node["hi"], (at, thi, llo, lhi))
        else:
            rec(node["lo"], (tlo, thi, llo, at))
            rec(node["hi"], (tlo, thi, at, lhi))

    rec(tree["root"], rect0)
    return out


def iter_internal(node, rect):
    if node.get("leaf", False) or "axis" not in node:
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    yield (node, rect)
    if node["axis"] == "tau":
        yield from iter_internal(node["lo"], (tlo, at, llo, lhi))
        yield from iter_internal(node["hi"], (at, thi, llo, lhi))
    else:
        yield from iter_internal(node["lo"], (tlo, thi, llo, at))
        yield from iter_internal(node["hi"], (tlo, thi, at, lhi))


def main():
    t0 = time.perf_counter()
    inv = qc.precompute(MODEL)
    log(f"[precompute] {time.perf_counter() - t0:.1f}s")

    x = np.asarray(inv["bin_x_all"], float)  # log10 lambda[A]
    y = np.asarray(inv["bin_y_all"], float)  # -log10 tau(tau_lambda=1)
    tau_ross = np.asarray(inv["tau_ross"], float)
    nlev = tau_ross.size
    # level thresholds of the descriptor step function: tau_full = [0, tau_ross...]
    tau_full = np.concatenate(([0.0], tau_ross))
    with np.errstate(divide="ignore"):
        thr = np.sort(np.unique(-np.log10(tau_full)))  # includes +inf for tau_full[0]=0
    tw = [-0.63, 7.0]
    lw = [3.0, 5.0]
    y_win = np.sort(np.unique(y[(y >= tw[0]) & (y < tw[1]) & (x >= lw[0]) & (x < lw[1])]))
    x_win = np.sort(np.unique(x[(y >= tw[0]) & (y < tw[1]) & (x >= lw[0]) & (x < lw[1])]))
    thr_win = thr[(thr > tw[0]) & (thr < tw[1])]
    log(f"[coords] nsub={x.size} distinct x={np.unique(x).size} distinct y={np.unique(y).size}")
    log(
        f"[coords] in-window points={int(((y >= tw[0]) & (y < tw[1]) & (x >= lw[0]) & (x < lw[1])).sum())}"
        f"  distinct x_in={x_win.size}  distinct y_in={y_win.size}"
    )
    log(f"[coords] level thresholds in window={thr_win.size} (all={thr.size}, nlev={nlev})")
    merged = np.sort(np.unique(np.concatenate([y_win, thr_win]))).tolist()
    log(f"[coords] merged tau canonical thresholds in window={len(merged)}")
    OUT["coords"] = dict(
        n_sub=int(x.size),
        n_x=int(np.unique(x).size),
        n_y=int(np.unique(y).size),
        n_in_window=int(((y >= tw[0]) & (y < tw[1]) & (x >= lw[0]) & (x < lw[1])).sum()),
        n_x_win=int(x_win.size),
        n_y_win=int(y_win.size),
        n_thr_win=int(thr_win.size),
        n_merged=int(len(merged)),
        n_lev=int(nlev),
    )

    def canon_positions(at, axis, span_lo, span_hi, mg):
        """Representative positions inside the same canonical class as `at` (membership+step class)."""
        if axis == "tau":
            vals = merged
        else:
            vals = x_win.tolist()
        lo = max([v for v in vals if v < at], default=span_lo)
        hi = min([v for v in vals if v >= at], default=span_hi)
        reps = []
        for cand in (0.5 * (lo + hi), lo + 1e-9, hi - 1e-9):
            if span_lo + mg + 1e-9 < cand < span_hi - mg - 1e-9:
                reps.append(float(cand))
        return reps

    def snap_tree(tree, axis_filter=None):
        """Deep-copy the tree with every cut moved to the midpoint of its canonical class."""
        t = json.loads(json.dumps(tree))
        for node, rect in list(
            iter_internal(
                t["root"],
                (
                    float(t["window_tau"][0]),
                    float(t["window_tau"][1]),
                    float(t["window_lam"][0]),
                    float(t["window_lam"][1]),
                ),
            )
        ):
            axis = node["axis"]
            if axis_filter and axis != axis_filter:
                continue
            mg = 0.15 if axis == "tau" else 0.10
            tlo, thi, llo, lhi = rect
            slo, shi = (tlo, thi) if axis == "tau" else (llo, lhi)
            reps = canon_positions(float(node["at"]), axis, slo, shi, mg)
            if reps:
                node["at"] = reps[0]
        return t

    TREES = [
        ("g05_s0_staged", "trees/atm5g/mean_atmosphere_group_05_s0.json"),
        ("g05_nofreeze", "trees/atm5g/mean_atmosphere_group_05_nofreeze.json"),
        ("g05_warmstart", "trees/atm5g/mean_atmosphere_group_05_warmstart.json"),
        ("g06_s0_on_g05", "trees/atm5g/mean_atmosphere_group_06_s0.json"),
        ("g06_s1_on_g05", "trees/atm5g/mean_atmosphere_group_06_s1.json"),
    ]

    # --- E1 + E2 -----------------------------------------------------------------
    OUT["E1_E2"] = []
    for name, path in TREES:
        tree = load(path)
        r, dt = score(tree)
        rec = dict(
            name=name,
            rms=r["rms"],
            n_empty=r["n_empty"],
            assigned=r["assigned"],
            hash=part_hash(r["band_index"]),
            t=round(dt, 2),
        )
        snapped = snap_tree(tree)
        r2, dt2 = score(snapped)
        rec["rms_snapped"] = r2["rms"]
        rec["hash_snapped"] = part_hash(r2["band_index"])
        rec["group_edges"] = np.asarray(r["group_tau_edges"]).round(4).tolist()
        rec["lam_edges"] = np.asarray(r["group_lam_edges"]).round(4).tolist()
        rec["i_top_bot"] = None  # filled below for the staged tree only (cheap: rerun)
        OUT["E1_E2"].append(rec)
        log(
            f"[E1/E2] {name:16s} rms={r['rms']:.6e} snapped={r2['rms']:.6e} "
            f"hash_eq={rec['hash'] == rec['hash_snapped']} part_eq={np.array_equal(r['band_index'], r2['band_index'])}"
        )

    # per-group i_top/i_bot of the staged tree: recompute the reducer on the fly
    import tausort as ts

    st = load("trees/atm5g/mean_atmosphere_group_05_s0.json")
    band_index = ts.assign_tree(
        inv["tau_at_lam1"], inv["wl_centers"], st["root"], list(st["window_tau"]), list(st["window_lam"])
    )
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))
    gte, gle = ts.build_group_specs_tree(st["root"], [clamped_top, float(st["window_tau"][1])], list(st["window_lam"]))
    sp = ts.sort_weighted_opacity_per_tau_bin(
        atm=inv["atm"],
        odf=inv["odf"],
        interpolated_opacity=inv["interpolated_opacity"],
        tau_rosseland=inv["tau_ross"],
        band_index=band_index,
        group_tau_edges=gte,
        wavelength_grid_subbins_centers=inv["wl_centers"],
        write_debug_json=False,
        verbose=False,
    )
    OUT["clamped_top"] = clamped_top
    OUT["staged_groups"] = [
        dict(
            g=g,
            members=sp[g]["members"],
            i_top=sp[g]["i_top"],
            i_bot=sp[g]["i_bot"],
            T_top=sp[g]["T_top"],
            T_bot=sp[g]["T_bot"],
            dyn_range=float(
                np.max(sp[g]["sorted_weighted_kappa_bot"])
                / np.min(sp[g]["sorted_weighted_kappa_bot"][sp[g]["sorted_weighted_kappa_bot"] > 0])
            ),
        )
        for g in range(len(gte))
        if not sp[g].get("empty", False)
    ]
    log(f"[groups] clamped_top={clamped_top:.4f}  " + json.dumps(OUT["staged_groups"]))

    # --- E3: same partition, different positions (root tau cut) -------------------
    root_at = float(st["root"]["at"])
    y_lo = max([v for v in y_win.tolist() if v < root_at])
    y_hi = min([v for v in y_win.tolist() if v >= root_at])
    log(f"[E3] root tau cut={root_at} membership gap=({y_lo:.4f},{y_hi:.4f}) width={y_hi - y_lo:.4f}")
    OUT["E3"] = []
    n_samp = 40
    for at in np.linspace(y_lo + 1e-6, y_hi - 1e-6, n_samp):
        t = json.loads(json.dumps(st))
        t["root"]["at"] = float(at)
        r, _ = score(t)
        OUT["E3"].append(dict(at=round(float(at), 5), rms=r["rms"], hash=part_hash(r["band_index"])))
    hs = {e["hash"] for e in OUT["E3"]}
    rs = sorted({round(e["rms"], 6) for e in OUT["E3"]})
    log(
        f"[E3] {n_samp} positions in one membership gap: distinct partitions={len(hs)} "
        f"distinct rms={len(rs)} -> {[f'{v:.6e}' for v in rs]}"
    )

    # --- E4: one-cut-complete sweep of the root tau cut over ALL canonical classes -
    # canonical cut positions for the root: midpoints between consecutive merged thresholds,
    # clipped to (window_lo + min_gap, window_hi - min_gap)
    mids = [0.5 * (merged[i] + merged[i + 1]) for i in range(len(merged) - 1)]
    mids = [m for m in mids if tw[0] + 0.15 + 1e-9 < m < tw[1] - 0.15 - 1e-9]
    OUT["E4"] = []
    best = None
    for m in mids:
        t = json.loads(json.dumps(st))
        t["root"]["at"] = float(m)
        r, _ = score(t)
        OUT["E4"].append(dict(at=round(float(m), 4), rms=r["rms"], hash=part_hash(r["band_index"])))
        if best is None or r["rms"] < best[1]:
            best = (float(m), r["rms"])
    log(
        f"[E4] root-tau single-cut sweep over {len(mids)} canonical positions: "
        f"best at={best[0]:.4f} rms={best[1]:.6e}   (staged root=1.87 rms={OUT['E1_E2'][0]['rms']:.6e})"
    )

    # --- E5: min_opacity_delta gate ------------------------------------------------
    r_a, _ = score(st, min_opacity_delta=1.0)
    r_b, _ = score(st, min_opacity_delta=1.000000001)
    r_c, _ = score(st, min_opacity_delta=1.0e9)
    OUT["E5"] = dict(
        rms_delta_1=r_a["rms"], rms_delta_1p1=r_b["rms"], rms_delta_huge=r_c["rms"], n_bands=r_c["n_bands"]
    )
    log(
        f"[E5] min_opacity_delta: 1.0 -> {r_a['rms']:.6e}, 1.000000001 -> {r_b['rms']:.6e}, "
        f"1e9 -> {r_c['rms']:.6e} (gate fires only at huge delta => default gate is dead)"
    )

    # --- E6: band decomposition ------------------------------------------------------
    # A band's Q depends only on its own (members, i_bot). Move the *deep* leaf structure and check
    # that bands whose (members, i_bot) are unchanged keep identical q_per_band rows.
    t1 = json.loads(json.dumps(st))
    t1["root"]["hi"]["at"] = float(t1["root"]["hi"]["at"] + 0.15)  # move only the deep tau cut
    r1, _ = score(st)
    r2, _ = score(t1)
    same = []
    for b in range(r1["n_bands"]):
        m1, m2 = int(r1["members"][b]), int(r2["members"][b])
        q1 = np.asarray(r1["q_per_band"][b])
        q2 = np.asarray(r2["q_per_band"][b])
        same.append(dict(band=int(b), members1=m1, members2=m2, q_identical=bool(np.array_equal(q1, q2))))
    OUT["E6"] = dict(
        rms_staged=r1["rms"],
        rms_deep_moved=r2["rms"],
        bands=same,
        q_is_sum_of_bands=bool(
            np.allclose(np.asarray(r1["q"]), np.asarray(r1["q_per_band"]).sum(axis=0), rtol=0, atol=1e-30)
        ),
    )
    log("[E6] band rows: " + json.dumps(same))
    log(f"[E6] q == sum(q_per_band): {OUT['E6']['q_is_sum_of_bands']}")

    with open(os.path.join(TMP, "A_probe_log.json"), "w") as fh:
        json.dump(OUT, fh, indent=1)
    log(f"[done] {time.perf_counter() - t0:.1f}s total; wrote A_probe_log.json")


if __name__ == "__main__":
    main()
