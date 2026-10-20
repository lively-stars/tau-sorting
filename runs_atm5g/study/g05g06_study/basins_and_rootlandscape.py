"""B-study follow-up: basin multiplicity among campaign winners + full canonical root-tau landscape.

1. Load all 27 trees/atm5g winners, compute partition signatures -> how many distinct
   partitions the campaign's 27 runs cover.
2. Score every distinct partition on g05 (<=27 evals): basin-multiplicity table.
3. Complete sweep of ALL canonical root tau cuts (2-leaf split trees, and g06-template
   granddaughters where feasible) on g05 -> the tau-only landscape the staged path samples.
"""

from __future__ import annotations

import copy
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402
import qrad_optimize as qo  # noqa: E402
import tausort as ts  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
WIN = (-0.63, 7.0)
OUT = Path("/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study")
MG_TAU = 0.15
N = [0]
T0 = time.perf_counter()


def log(*a):
    print(f"[{time.perf_counter() - T0:7.1f}s]", *a, flush=True)


inv = qc.precompute(MODEL)
qc.reference(MODEL)
wt, wl = WIN, (3.0, 5.0)
tau_c = np.asarray(inv["tau_at_lam1"], float)
inside = (
    (tau_c >= wt[0])
    & (tau_c < wt[1])
    & (np.log10(np.asarray(inv["wl_centers"], float) * 1e8) >= 3.0)
    & (np.log10(np.asarray(inv["wl_centers"], float) * 1e8) < 5.0)
)
TU = np.unique(tau_c[inside])


def score(tree):
    N[0] += 1
    return qc.score_binning(None, None, None, model=MODEL, window=WIN, binning_tree=tree)


def sig(tree):
    gi = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], tree["root"], tree["window_tau"], tree["window_lam"])
    vals, first = np.unique(gi, return_index=True)
    order = np.argsort(first)
    remap = np.empty(gi.max() + 2, dtype=np.int64)
    for rank, k in enumerate(order):
        remap[vals[k] + 1] = rank
    return tuple(remap[gi + 1].tolist())


def load_tree(path):
    tr = json.loads(Path(path).read_text())

    def clean(n):
        if qo._is_leaf(n):
            return
        n.pop("frozen", None)
        clean(n["lo"])
        clean(n["hi"])

    clean(tr["root"])
    return tr


# 1 + 2: basin multiplicity
groups = {}
for f in sorted(glob.glob("trees/atm5g/*.json")):
    tr = load_tree(f)
    groups.setdefault(sig(tr), []).append(Path(f).stem)
log(f"campaign winners: {sum(len(v) for v in groups.values())} runs -> {len(groups)} distinct partitions")
rows = []
for k, names in groups.items():
    tr = load_tree(f"trees/atm5g/{names[0]}.json")
    r = score(tr)
    root = tr["root"].get("axis"), float(tr["root"]["at"])
    rows.append((r["rms"], root, len(names), names[:4]))
rows.sort()
for rms, root, cnt, names in rows:
    log(f"  rms={rms:.5e} root={root} runs={cnt} e.g. {names}")

# 3: complete canonical root-tau sweep, 2-leaf split trees (tau-only topology)
log("canonical root-tau sweep: 2-leaf split trees")
coords = [c for c in TU if wt[0] + MG_TAU <= c <= wt[1] - MG_TAU]
res = []
for c in coords:
    tr = {
        "window_tau": [wt[0], wt[1]],
        "window_lam": [3.0, 5.0],
        "root": {"axis": "tau", "at": float(c), "lo": {"leaf": True}, "hi": {"leaf": True}},
    }
    res.append((float(c), float(score(tr)["rms"])))
best = min(res, key=lambda x: x[1])
log(f"  {len(res)} canonical root cuts scored; best root={best[0]:.3f} rms={best[1]:.4e}")
log("  " + " ".join(f"{c:.2f}:{r:.2e}" for c, r in res[:20]))
log("  " + " ".join(f"{c:.2f}:{r:.2e}" for c, r in res[20:40]))
log("  " + " ".join(f"{c:.2f}:{r:.2e}" for c, r in res[40:60]))
log("  " + " ".join(f"{c:.2f}:{r:.2e}" for c, r in res[60:]))
(OUT / "rootsweep_2leaf.json").write_text(json.dumps(res))

# 3b: the same completeness test but with the g06 winner's inner structure grafted on top of
# each feasible root cut (root -> lam@3.82 -> tau chain / leaf), i.e. "root-complete x fixed shape"
log("root-complete x g06 inner shape (graft the g06 lo-subtree under each feasible root)")
g06 = load_tree("trees/atm5g/mean_atmosphere_group_06_s0.json")
inner = copy.deepcopy(g06["root"]["lo"])
res2 = []
for c in coords:
    tr = {
        "window_tau": [wt[0], wt[1]],
        "window_lam": [3.0, 5.0],
        "root": {"axis": "tau", "at": float(c), "lo": copy.deepcopy(inner), "hi": {"leaf": True}},
    }
    if not qo._tree_feasible(tr, MG_TAU, 0.10):
        continue
    res2.append((float(c), float(score(tr)["rms"])))
if res2:
    b2 = min(res2, key=lambda x: x[1])
    log(
        f"  {len(res2)} feasible grafted roots; best root={b2[0]:.3f} rms={b2[1]:.4e}; "
        f"range {min(r for _, r in res2):.3e}..{max(r for _, r in res2):.3e}"
    )
    log("  " + " ".join(f"{c:.2f}:{r:.2e}" for c, r in res2))
    (OUT / "rootsweep_g06shape.json").write_text(json.dumps(res2))
log(f"TOTAL evals={N[0]} wall={time.perf_counter() - T0:.1f}s")
