"""B-study main experiment: cost measurement + structure counts + targeted probes on g05.

ONE warm process, staged with flushed prints:
  S1  cost: 10 fixed + 10 perturbed score_binning evals -> s/eval
  S2  cost breakdown: cProfile of 3 evals
  S3  score the campaign trees (g05 staged / nofreeze / warmstart / g06) on g05
  S4  structure counts: distinct coords, canonical 1D-sweep sizes, fine-grid candidates
  S5a root-cut sweep on the g06 winner shape and on the g05 winner shape
  S5b 1D-sweep-to-fixed-point from 3 starts, partition-memoized
  S5c refinement monotonicity probe (split chain)
  S6  COMPLETE enumeration of 5-leaf tau-chains over the union of campaign tau-cut
      positions (+/- neighbors) -- a runnable 'restricted-family complete' demo
"""

from __future__ import annotations

import copy
import cProfile
import io
import itertools
import json
import pstats
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402
import qrad_optimize as qo  # noqa: E402
import tausort as ts  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
WIN = (-0.63, 7.0)  # scoring window: log10 tau_Ross
WT, WL = (-0.63, 7.0), (3.0, 5.0)
OUT = Path("/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study")
MG_TAU, MG_LAM = 0.15, 0.10
EVAL_CAP = 1200  # hard eval cap for this script
N_EVALS = [0]
T0 = time.perf_counter()


def log(*a):
    print(f"[{time.perf_counter() - T0:7.1f}s]", *a, flush=True)


inv = qc.precompute(MODEL)
qc.reference(MODEL)
log("precompute+reference done (warm)")

tau_c = np.asarray(inv["tau_at_lam1"], dtype=float)
lam_c = np.log10(np.asarray(inv["wl_centers"], dtype=float) * 1e8)
wt, wl = WT, WL
inside = (tau_c >= wt[0]) & (tau_c < wt[1]) & (lam_c >= wl[0]) & (lam_c < wl[1])
TU = np.unique(tau_c[inside])
LA = np.unique(lam_c[inside])
log(
    f"inside-window sub-bins {int(inside.sum())}/{tau_c.size}; distinct tau coords={TU.size} "
    f"(min {TU.min():.3f} max {TU.max():.3f}); distinct lam coords={LA.size}"
)


def score(tree):
    N_EVALS[0] += 1
    assert N_EVALS[0] <= EVAL_CAP, f"eval cap {EVAL_CAP} exceeded"
    return qc.score_binning(None, None, None, model=MODEL, window=WIN, binning_tree=tree)


def sig(tree):
    gi = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], tree["root"], tree["window_tau"], tree["window_lam"])
    vals, first = np.unique(gi, return_index=True)
    order = np.argsort(first)
    remap = np.empty(gi.max() + 2, dtype=np.int64)
    for rank, k in enumerate(order):
        remap[vals[k] + 1] = rank
    return tuple(remap[gi + 1].tolist())


def load_tree(name):
    p = Path(f"trees/atm5g/{name}.json")
    if not p.exists():
        return None
    tr = json.loads(p.read_text())

    def clean(n):
        if qo._is_leaf(n):
            return
        n.pop("frozen", None)
        clean(n["lo"])
        clean(n["hi"])

    clean(tr["root"])
    return tr


# ---------------------------------------------------------------- S1 cost
log("S1: cost")
base = load_tree("mean_atmosphere_group_05_s0") or qo.tree_from_lpt(
    [-0.63 + 7.63 * k / 5 for k in range(1, 5)], [[3.0, 5.0]] * 4
)
ts_fixed = []
for _ in range(10):
    t = time.perf_counter()
    r = score(base)
    ts_fixed.append(time.perf_counter() - t)
log(
    f"  fixed tree rms={r['rms']:.5e} mean={statistics.mean(ts_fixed):.3f}s "
    f"median={statistics.median(ts_fixed):.3f}s min={min(ts_fixed):.3f}s max={max(ts_fixed):.3f}s"
)
ts_pert = []
for i in range(10):
    t_tree = copy.deepcopy(base)
    nodes = [n for n, _lo, _hi in qo._iter_internal(t_tree["root"], qo._root_rect(t_tree))]
    n = nodes[i % len(nodes)]
    n["at"] = float(n["at"]) + 0.01 * (1 if i % 2 else -1)
    t = time.perf_counter()
    r = score(t_tree)
    ts_pert.append(time.perf_counter() - t)
all_t = ts_fixed + ts_pert
S_PER_EVAL = statistics.median(all_t)
log(
    f"  20 evals: mean={statistics.mean(all_t):.3f}s median={S_PER_EVAL:.3f}s "
    f"min={min(all_t):.3f}s max={max(all_t):.3f}s  (machine also runs a background campaign)"
)

# ---------------------------------------------------------------- S2 breakdown
log("S2: cProfile (3 evals)")
pr = cProfile.Profile()
pr.enable()
for _ in range(3):
    score(base)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(18)
prof = "\n".join(s.getvalue().splitlines()[:34])
(OUT / "profile_g05.txt").write_text(prof)
for line in prof.splitlines():
    log("   " + line)

# ---------------------------------------------------------------- S3 campaign trees
log("S3: campaign trees scored on g05")
TREES = {}
for name in [
    "mean_atmosphere_group_05_s0",
    "mean_atmosphere_group_05_nofreeze",
    "mean_atmosphere_group_05_warmstart",
    "mean_atmosphere_group_06_s0",
    "mean_atmosphere_group_06_s1",
    "G2_1D_s0",
]:
    tr = load_tree(name)
    if tr is None:
        continue
    r = score(tr)
    TREES[name] = (tr, r["rms"])
    rects = list(qo._leaf_rects(tr["root"], qo._root_rect(tr)))
    log(
        f"  {name:38s} rms={r['rms']:.5e} leaves={len(rects)} n_empty={r['n_empty']} "
        f"root={tr['root'].get('axis')}@{float(tr['root']['at']):.3f}"
    )
    log(f"       rects {[tuple(round(x, 3) for x in rr) for rr in rects]}")

# ---------------------------------------------------------------- S4 structure counts
log("S4: structure counts")


def canonical_positions(axis, lo, hi, max_n=None, must_include=()):
    coords = TU if axis == "tau" else LA
    brk = [float(lo)] + [float(c) for c in coords if lo < c < hi] + [float(hi)]
    cands = [0.5 * (brk[i] + brk[i + 1]) for i in range(len(brk) - 1)]
    if max_n is not None and len(cands) > max_n:
        idx = np.unique(np.linspace(0, len(cands) - 1, int(max_n)).round().astype(int))
        cands = [cands[i] for i in idx] + [p for p in must_include if lo < p < hi]
        cands = sorted({round(c, 9) for c in cands})
    return cands


def sweep_sizes(tree):
    out = []
    for n, lo_, hi_ in qo._iter_internal(tree["root"], qo._root_rect(tree)):
        out.append((n["axis"], round(lo_, 2), round(hi_, 2), len(canonical_positions(n["axis"], lo_, hi_))))
    return out


for nm, (tr, rms) in TREES.items():
    sz = sweep_sizes(tr)
    log(f"  {nm}: canonical 1D-sweep sizes {sz} total={sum(c for *_, c in sz)}")
log(
    f"  canonical root-cut candidates: tau={len(canonical_positions('tau', wt[0], wt[1]))} "
    f"lam={len(canonical_positions('lam', wl[0], wl[1]))}"
)
log(
    f"  tau-chain 5-leaf family size (canonical tau gaps) = C({TU.size},4) = "
    f"{len(list(itertools.combinations(range(TU.size), 4)))}"
)

# campaign coordinate set
camp_tau, camp_lam, n_winners = set(), set(), 0
import glob  # noqa: E402

for f in glob.glob("trees/atm5g/*.json"):
    tr = load_tree(Path(f).stem)
    if tr is None:
        continue
    n_winners += 1
    for n, _lo, _hi in qo._iter_internal(tr["root"], qo._root_rect(tr)):
        (camp_tau if n["axis"] == "tau" else camp_lam).add(round(float(n["at"]), 3))
log(f"  campaign winners: {n_winners}; distinct tau cut positions={len(camp_tau)} {sorted(camp_tau)}")
log(f"  distinct lam cut positions={len(camp_lam)} {sorted(camp_lam)}")

# ---------------------------------------------------------------- S5a root sweeps
log("S5a: root-cut sweeps (other cuts held)")


def move_root(tree, at):
    t = copy.deepcopy(tree)
    t["root"]["at"] = float(at)
    for n, _lo, _hi in qo._iter_internal(t["root"], qo._root_rect(t)):
        n.pop("frozen", None)
    return t if qo._tree_feasible(t, MG_TAU, MG_LAM) else None


for name in ("mean_atmosphere_group_06_s0", "mean_atmosphere_group_05_s0"):
    if name not in TREES:
        continue
    tr = TREES[name][0]
    if qo._is_leaf(tr["root"]) or tr["root"]["axis"] != "tau":
        continue
    lo_, hi_ = qo._root_rect(tr)[0], qo._root_rect(tr)[1]
    cands = canonical_positions("tau", lo_, hi_, max_n=30)
    res = []
    for p in cands:
        t = move_root(tr, p)
        if t is None:
            continue
        res.append((round(p, 3), float(score(t)["rms"])))
    best = min(res, key=lambda x: x[1])
    log(
        f"  {name}: {len(res)} feasible root positions; best root={best[0]} rms={best[1]:.4e}; "
        f"current root={float(tr['root']['at']):.3f}; range {min(r for _, r in res):.3e}..{max(r for _, r in res):.3e}"
    )
    log("    " + " ".join(f"{p:.2f}:{r:.2e}" for p, r in res))
    (OUT / f"rootsweep_{name}.json").write_text(json.dumps(res))

# ---------------------------------------------------------------- S5b 1D fixed point + memo
log("S5b: 1D-sweep-to-fixed-point (rolled canonical positions, <=8 per cut) + partition memo")
MEMO = {}
MEMO_HITS = [0]


def cost_memo(tree):
    k = sig(tree)
    if k in MEMO:
        MEMO_HITS[0] += 1
        return MEMO[k]
    MEMO[k] = float(score(tree)["rms"])
    return MEMO[k]


def sweep_fixed_point(tree, cost_fn, max_n=8, rounds=3):
    t = copy.deepcopy(tree)
    for n, _lo, _hi in qo._iter_internal(t["root"], qo._root_rect(t)):
        n.pop("frozen", None)
    best = cost_fn(t)
    hist = [best]
    for _ in range(rounds):
        improved = False
        for node, lo_, hi_ in list(qo._iter_internal(t["root"], qo._root_rect(t))):
            mg = MG_TAU if node["axis"] == "tau" else MG_LAM
            cur = float(node["at"])
            cands = [
                p
                for p in canonical_positions(node["axis"], lo_, hi_, max_n=max_n, must_include=(cur,))
                if p > lo_ + mg - 1e-12 and p < hi_ - mg + 1e-12
            ]
            bc, ba = best, cur
            for p in cands:
                node["at"] = p
                if not qo._tree_feasible(t, MG_TAU, MG_LAM):
                    continue
                c = cost_fn(t)
                if c < bc - 1e-12:
                    bc, ba = c, p
            node["at"] = ba
            if bc < best - 1e-12:
                best, improved = bc, True
                hist.append(best)
        if not improved:
            break
    return t, best, hist


for nm in ("mean_atmosphere_group_05_s0", "mean_atmosphere_group_06_s0", "mean_atmosphere_group_05_nofreeze"):
    if nm not in TREES:
        continue
    tr, r0 = TREES[nm]
    if time.perf_counter() - T0 > 300:
        log("  (wall guard: stop S5b)")
        break
    e0, h0 = N_EVALS[0], MEMO_HITS[0]
    t1 = time.perf_counter()
    ft, fc, hist = sweep_fixed_point(tr, cost_memo)
    log(
        f"  start={nm:34s} {r0:.4e} -> {fc:.4e}  evals={N_EVALS[0] - e0} memo-hits={MEMO_HITS[0] - h0} "
        f"wall={time.perf_counter() - t1:.1f}s hist={[f'{h:.3e}' for h in hist]}"
    )

# synthetic chain start (uniform 5-leaf tau chain)
syn = qo.tree_from_lpt([1.0, 1.5, 2.0, 2.5], [[3.0, 5.0]] * 4)
r0 = float(score(syn)["rms"])
e0, h0 = N_EVALS[0], MEMO_HITS[0]
t1 = time.perf_counter()
ft, fc, hist = sweep_fixed_point(syn, cost_memo)
log(
    f"  start=synthetic chain[1.0,1.5,2.0,2.5]   {r0:.4e} -> {fc:.4e}  evals={N_EVALS[0] - e0} "
    f"memo-hits={MEMO_HITS[0] - h0} wall={time.perf_counter() - t1:.1f}s"
)

# ---------------------------------------------------------------- S5c monotonicity
log("S5c: refinement monotonicity (split chain from the g06 winner)")


def split_leaf(tree, path, axis, frac=0.5):
    t = copy.deepcopy(tree)
    leaf = qo._node_at_path(t["root"], path)
    rects = {tuple(p): r for p, r in qo._iter_leaves_with_path(t["root"], qo._root_rect(t))}
    r = rects[tuple(path)]
    mid = r[0] + frac * (r[1] - r[0]) if axis == "tau" else r[2] + frac * (r[3] - r[2])
    leaf.clear()
    leaf.update({"axis": axis, "at": mid, "lo": {"leaf": True}, "hi": {"leaf": True}})
    return t if qo._tree_feasible(t, MG_TAU, MG_LAM) else None


if "mean_atmosphere_group_06_s0" in TREES:
    t = TREES["mean_atmosphere_group_06_s0"][0]
    prev = float(score(t)["rms"])
    log(f"  0 splits (g06 winner)          leaves=5 rms={prev:.5e}")
    for k in range(3):
        leaves = list(qo._iter_leaves_with_path(t["root"], qo._root_rect(t)))
        leaves.sort(key=lambda pr: (pr[1][1] - pr[1][0]) * (pr[1][3] - pr[1][2]), reverse=True)
        done = False
        for path, _rect in leaves:
            for axis in ("tau", "lam"):
                t2 = split_leaf(t, path, axis)
                if t2 is None:
                    continue
                r = float(score(t2)["rms"])
                mark = "REFINE-WORSENED" if r > prev + 1e-9 else "refine-improved"
                log(
                    f"  {k + 1} splits axis={axis}  leaves={len(list(qo._leaf_rects(t2['root'], qo._root_rect(t2))))} "
                    f"rms={r:.5e} {mark} (prev {prev:.5e})"
                )
                t, prev, done = t2, r, True
                break
            if done:
                break

# ---------------------------------------------------------------- S6 restricted-family complete (tau chains)
log("S6: complete enumeration of 5-leaf TAU-CHAINS over campaign tau cuts +/- neighbors")
cand = set()
for c in camp_tau:
    for d in (-0.30, -0.15, 0.0, 0.15, 0.30):
        v = c + d
        if wt[0] + MG_TAU <= v <= wt[1] - MG_TAU and min(TU) - 0.05 < v:
            cand.add(round(v, 4))
# snap each candidate to the nearest canonical gap (so the partition is canonical)
gap_pos = canonical_positions("tau", wt[0], wt[1])
cand_pos = sorted({min(gap_pos, key=lambda g: abs(g - c)) for c in cand})
log(f"  {len(cand_pos)} candidate tau positions: {[round(c, 2) for c in cand_pos]}")
combos = [c for c in itertools.combinations(cand_pos, 4) if qo._min_gap_ok(c, MG_TAU)]
log(f"  feasible 5-leaf chains: {len(combos)}")
results = []
for c in combos:
    if N_EVALS[0] > EVAL_CAP - 150:
        log("  (eval guard: enumeration truncated)")
        break
    tr = qo.tree_from_lpt(list(c), [[3.0, 5.0]] * 4)
    results.append((float(score(tr)["rms"]), c))
results.sort(key=lambda x: x[0])
log(f"  scored {len(results)} chains; best 6:")
for rms, c in results[:6]:
    log(f"    {rms:.5e}  cuts={[round(x, 3) for x in c]}")
memo = {}
log(
    "  partition-dedup of the enumerated chains: "
    f"{len({sig(qo.tree_from_lpt(list(c), [[3.0, 5.0]] * 4)) for _r, c in results[:60]})} distinct / "
    f"{len(results[:60])} (first 60)"
)

log(f"TOTAL evals={N_EVALS[0]} wall={time.perf_counter() - T0:.1f}s  memo entries={len(MEMO)} hits={MEMO_HITS[0]}")
