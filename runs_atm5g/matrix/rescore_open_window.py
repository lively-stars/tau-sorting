#!/usr/bin/env python3
"""Re-score the paper's 12x12 cross-atmosphere matrix (paper_v2.json winners, released trees) with
the open-ended tau window in tausort.assign_tree (extend_tau_window=True, the default since
2026-12-09). Before the fix, sub-bins whose tau_lambda=1 level fell outside window_tau
[-0.63, 7.0] were dropped from every band. Writes matrix_rms_openwin.json next to this script
(old values kept under rms_old). Run from the repo root:
  uv run python runs_atm5g/matrix/rescore_open_window.py
"""

import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
import qrad_core as qc  # noqa: E402
import tausort as ts  # noqa: E402

P2 = json.load(open(REPO / "runs_atm5g/paper_v2.json"))
ATMS, LABELS, OLD = P2["matrix"]["atms"], P2["matrix"]["labels"], P2["matrix"]["rms"]


def released(rel):
    return json.load(open(REPO / "runs_atm5g/released_trees" / (rel.replace("/", "__").replace(".json", "") + ".json")))


TREES = {lab: released(P2["winners"][atm]["tree"]) for atm, lab in zip(ATMS, LABELS)}


def main():
    new, dropped = {lab: {} for lab in LABELS}, {}
    t0 = time.time()
    for atm, tlab in zip(ATMS, LABELS):  # atmosphere-outer: one precompute per column
        name = atm + ".dat"
        inv = qc.inv_for(name)
        tw, lw = TREES[tlab]["window_tau"], TREES[tlab]["window_lam"]
        strict = ts.assign_tree(
            inv["tau_at_lam1"], inv["wl_centers"], TREES[tlab]["root"], tw, lw, extend_tau_window=False
        )
        opened = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], TREES[tlab]["root"], tw, lw)
        dropped[tlab] = int(np.sum((strict < 0) & (opened >= 0)))
        for lab in LABELS:
            new[lab][tlab] = float(
                qc.score_binning(None, None, None, name, binning_tree=TREES[lab], smooth_window=15)["rms"]
            )
        qc._INV_CACHE.pop(name, None)
        qc._REF_CACHE.pop(name, None)
        print(
            f"column {tlab} done ({time.time() - t0:.0f}s): {dropped[tlab]} sub-bins recovered; "
            f"diag {new[tlab][tlab]:.3e} (old {OLD[tlab][tlab]:.3e})",
            flush=True,
        )
    json.dump(
        {"atms": ATMS, "labels": LABELS, "recovered_subbins": dropped, "rms": new, "rms_old": OLD},
        open(HERE / "matrix_rms_openwin.json", "w"),
        indent=1,
    )
    print("saved", HERE / "matrix_rms_openwin.json")


if __name__ == "__main__":
    main()
