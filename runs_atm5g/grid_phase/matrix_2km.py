#!/usr/bin/env python3
"""Re-score the paper's 12x12 cross-atmosphere matrix on atmospheres resampled to a finer grid.

Each model in models/ is interpolated onto a uniform DZ_FINE grid (log rho, log p and T linear
in z), so the rms no longer depends on where the 10 km points fall on the sharp cooling front
near tau_Ross ~ 1 (see grid_phase.png). Rows = paper winners (released trees, paper_v2.json),
columns = atmosphere scored on. Writes matrix_2km.json / .csv / .png next to this script.
Run from the repo root:  uv run python runs_atm5g/grid_phase/matrix_2km.py
"""

import json
import pathlib
import sys
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
import qrad_core as qc  # noqa: E402

DZ_FINE = 2.0e5  # 2 km
WINDOW = (-5.0, 3.0)
P2 = json.load(open(REPO / "runs_atm5g/paper_v2.json"))
ATMS = P2["matrix"]["atms"]
LABELS = P2["matrix"]["labels"]
OLD = P2["matrix"]["rms"]


def released(tree_rel):
    return json.load(
        open(REPO / "runs_atm5g/released_trees" / (tree_rel.replace("/", "__").replace(".json", "") + ".json"))
    )


TREES = {lab: released(P2["winners"][atm]["tree"]) for atm, lab in zip(ATMS, LABELS)}


def refine(atm, outdir):
    a = np.loadtxt(REPO / f"models/{atm}.dat")[::-1]  # z ascending
    z = a[:, 0]
    zn = np.arange(z[0], z[-1] + 1.0, DZ_FINE)
    b = np.column_stack(
        [
            zn,
            np.exp(np.interp(zn, z, np.log(a[:, 1]))),
            np.exp(np.interp(zn, z, np.log(a[:, 2]))),
            np.interp(zn, z, a[:, 3]),
        ]
    )[::-1]
    name = f"{atm}_dz2km.dat"
    np.savetxt(outdir / name, b)
    return name


def main():
    new = {lab: {} for lab in LABELS}
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        qc.MODELS_DIR = td
        for atm, tlab in zip(ATMS, LABELS):  # atmosphere-outer: one precompute per column
            name = refine(atm, td)
            for lab in LABELS:
                r = qc.score_binning(None, None, None, name, binning_tree=TREES[lab], window=WINDOW, smooth_window=15)
                new[lab][tlab] = float(r["rms"])
            qc._INV_CACHE.pop(name, None)
            qc._REF_CACHE.pop(name, None)
            print(
                f"column {tlab} done ({time.time() - t0:.0f}s): diag {new[tlab][tlab]:.3e} (10 km {OLD[tlab][tlab]:.3e})",
                flush=True,
            )

    json.dump(
        {"atms": ATMS, "labels": LABELS, "dz_cm": DZ_FINE, "rms": new, "rms_10km": OLD},
        open(HERE / "matrix_2km.json", "w"),
        indent=1,
    )
    with open(HERE / "matrix_2km.csv", "w") as f:
        f.write("tree\\scored_on," + ",".join(LABELS) + "\n")
        for lab in LABELS:
            f.write(lab + "," + ",".join(f"{new[lab][t]:.5e}" for t in LABELS) + "\n")

    m_old = np.array([[OLD[r][c] for c in LABELS] for r in LABELS]) / 1e7
    m_new = np.array([[new[r][c] for c in LABELS] for r in LABELS]) / 1e7
    fig, ax = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    vmax = max(m_old.max(), m_new.max())
    for a, m, title in [(ax[0], m_old, "10 km grid (paper, Fig. 10)"), (ax[1], m_new, "2 km grid")]:
        im = a.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(12):
            for j in range(12):
                a.text(
                    j,
                    i,
                    f"{m[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if m[i, j] > 0.55 * vmax else "#191919",
                    fontweight="bold" if i == j else "normal",
                )
        a.set_xticks(range(12), LABELS)
        a.set_yticks(range(12), LABELS)
        a.set_xlabel("scored on atmosphere")
        a.set_ylabel("binning optimized on")
        a.set_title(f"Q_rad rms [1e7], {title}", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Q_rad rms [1e7]")
    fig.savefig(HERE / "matrix_2km.png", dpi=150)
    print("saved", HERE / "matrix_2km.png")


if __name__ == "__main__":
    main()
