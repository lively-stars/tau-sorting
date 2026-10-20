"""Study C / phase J: extract the best clean tree from a D_<tag>.pkl and dump coords for that model."""

import json
import os
import pickle
import sys

TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
REPO = "/Users/cernetic/tau-sorting/tau-sorting"
sys.path.insert(0, REPO)
os.chdir(REPO)

tag = sys.argv[1]
with open(os.path.join(TMP, f"D_{tag}.pkl"), "rb") as fh:
    d = pickle.load(fh)
clean = sorted([r for r in d["results"] if r["n_empty"] == 0], key=lambda r: r["rms"])
best = clean[0]
out = os.path.join(TMP, f"best_{tag}_family.json")
with open(out, "w") as fh:
    json.dump(best["tree"], fh, indent=2)
print(f"[J] best {tag}: rms={best['rms']:.6e} n_groups={best['n_groups']} -> {out}")

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402

model = d["model"]
inv = qc.precompute(model)
np.savez(os.path.join(TMP, f"{tag}_coords.npz"), x=np.asarray(inv["bin_x_all"]), y=np.asarray(inv["bin_y_all"]))
print(f"[J] coords -> {tag}_coords.npz")
