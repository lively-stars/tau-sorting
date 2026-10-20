"""Study C / phase A: warm precompute of mean_atmosphere_group_05 + timing of known trees.

Run from the repo root:  PYTHONPATH=. uv run python <this script>
Writes: g05_coords.npz (bin_x_all, bin_y_all), phaseA_log.txt (stdout copy via shell tee)
"""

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


def load(p):
    with open(p) as fh:
        return json.load(fh)


t0 = time.perf_counter()
inv = qc.precompute(MODEL)
print(f"[A] precompute total {time.perf_counter() - t0:.1f}s", flush=True)
x = np.asarray(inv["bin_x_all"], dtype=np.float64)
y = np.asarray(inv["bin_y_all"], dtype=np.float64)
np.savez(os.path.join(TMP, "g05_coords.npz"), x=x, y=y)
print(f"[A] coords: n={x.size} distinct x={np.unique(x).size} distinct y={np.unique(y).size}", flush=True)
print(f"[A] x window data range [{x.min():.4f},{x.max():.4f}]  y [{y.min():.4f},{y.max():.4f}]", flush=True)

TREES = [
    ("g05_s0 (staged)", "trees/atm5g/mean_atmosphere_group_05_s0.json"),
    ("g05_s1", "trees/atm5g/mean_atmosphere_group_05_s1.json"),
    ("g05_nofreeze", "trees/atm5g/mean_atmosphere_group_05_nofreeze.json"),
    ("g05_warmstart", "trees/atm5g/mean_atmosphere_group_05_warmstart.json"),
    ("g06_s0 on g05", "trees/atm5g/mean_atmosphere_group_06_s0.json"),
    ("g06_s1 on g05", "trees/atm5g/mean_atmosphere_group_06_s1.json"),
    ("best_436 on g05", "trees/best_436.json"),
    ("k4_cap5_best on g05", "trees/k4_cap5_best.json"),
]

times = []
for name, p in TREES:
    tree = load(p)
    t = time.perf_counter()
    r = qc.score_binning(None, None, None, MODEL, binning_tree=tree)
    dt = time.perf_counter() - t
    times.append(dt)
    print(
        f"[A] {name:22s} rms={r['rms']:.4e} n_empty={r['n_empty']:2d} n_groups={r['n_groups']} "
        f"assigned={r['assigned']}/{r['total_subbins']} t={dt:.2f}s",
        flush=True,
    )

# steady-state s/call: repeat the staged tree
for i in range(3):
    t = time.perf_counter()
    r = qc.score_binning(None, None, None, MODEL, binning_tree=load(TREES[0][1]))
    dt = time.perf_counter() - t
    times.append(dt)
    print(f"[A] repeat {i}: rms={r['rms']:.4e} t={dt:.2f}s", flush=True)

print(f"[A] median s/call over {len(times)} calls = {np.median(times):.2f}s  (min {min(times):.2f})", flush=True)
print("[A] DONE", flush=True)
