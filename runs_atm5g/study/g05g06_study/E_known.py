"""Study C / phase E: directly score the named campaign trees on one model (cross-checks for
the report: e.g. g05's tree on g06, g06's native trees on g06).

Usage (from repo root, PYTHONPATH=.):
  uv run python E_known.py mean_atmosphere_group_06.dat
"""

import json
import os
import sys
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
sys.path.insert(0, REPO)
os.chdir(REPO)

import qrad_core as qc  # noqa: E402

TREES = {
    "g05_s0_staged": "trees/atm5g/mean_atmosphere_group_05_s0.json",
    "g05_s1": "trees/atm5g/mean_atmosphere_group_05_s1.json",
    "g05_nofreeze": "trees/atm5g/mean_atmosphere_group_05_nofreeze.json",
    "g05_warmstart": "trees/atm5g/mean_atmosphere_group_05_warmstart.json",
    "g06_s0": "trees/atm5g/mean_atmosphere_group_06_s0.json",
    "g06_s1": "trees/atm5g/mean_atmosphere_group_06_s1.json",
    "best_436": "trees/best_436.json",
    "k4_cap5_best": "trees/k4_cap5_best.json",
}

model = sys.argv[1] if len(sys.argv) > 1 else "mean_atmosphere_group_06.dat"
t0 = time.perf_counter()
qc.precompute(model)
print(f"[E] precompute {time.perf_counter() - t0:.1f}s", flush=True)
for name, p in TREES.items():
    with open(p) as fh:
        tree = json.load(fh)
    t = time.perf_counter()
    r = qc.score_binning(None, None, None, model, binning_tree=tree)
    print(
        f"[E] {model} <- {name:16s} rms={r['rms']:.6e} n_empty={r['n_empty']} n_groups={r['n_groups']} "
        f"t={time.perf_counter() - t:.2f}s",
        flush=True,
    )
print("[E] DONE", flush=True)
