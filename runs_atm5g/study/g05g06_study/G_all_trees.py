"""Study C / phase G: score every campaign tree on one model (cross-atmosphere transfer probe).

Usage (from repo root, PYTHONPATH=.):
  uv run python G_all_trees.py mean_atmosphere_group_05.dat
"""

import glob
import json
import os
import sys

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
sys.path.insert(0, REPO)
os.chdir(REPO)

import qrad_core as qc  # noqa: E402

model = sys.argv[1]
paths = sorted(glob.glob("trees/atm5g/*.json")) + ["trees/best_436.json", "trees/k4_cap5_best.json"]
qc.precompute(model)
rows = []
for p in paths:
    with open(p) as fh:
        tree = json.load(fh)
    r = qc.score_binning(None, None, None, model, binning_tree=tree)
    rows.append((r["rms"], r["n_empty"], p))
rows.sort()
print(f"[G] {model}: {len(rows)} campaign trees scored (sorted, best first):")
for rms, ne, p in rows:
    print(f"[G]   {rms:.6e}  n_empty={ne}  {p}")
