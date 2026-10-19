#!/usr/bin/env python
"""Cross-atmosphere 5-group transfer matrix.

For every atmosphere pick the best native cap-5 tree (campaign seeds + tracked
extras), then score every winner on every atmosphere. Writes JSON/CSV + heatmaps
(raw rms and foreign/native ratio) into this directory.
"""

import csv
import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

import qrad_core

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ATMS = ["G2_1D", "K4_p05"] + [f"mean_atmosphere_group_{i:02d}" for i in range(1, 11)]
LABELS = ["G2", "K4"] + [f"g{i:02d}" for i in range(1, 11)]
EXTRA = {
    "G2_1D": ["trees/best_436.json", "trees/seed5g_3.json"],
    "K4_p05": ["trees/k4_cap5_best.json"],
}
N = len(ATMS)


def load(rel):
    return json.load(open(REPO / rel))


def score(tree, atm):
    r = qrad_core.score_binning(None, None, None, f"{atm}.dat", binning_tree=tree)
    return float(r["rms"]), int(r.get("n_empty", 0))


print("=== warming per-atmosphere caches ===", flush=True)
for atm in ATMS:
    t0 = time.time()
    qrad_core.precompute(f"{atm}.dat")
    print(f"  {atm}: {time.time() - t0:.1f}s", flush=True)

print("\n=== native candidates ===", flush=True)
winners = {}
for atm in ATMS:
    cands = sorted((REPO / "trees" / "atm5g").glob(f"{atm}_s*.json"))
    cands += [REPO / p for p in EXTRA.get(atm, [])]
    best = None
    for c in cands:
        rms, n_empty = score(load(c.relative_to(REPO)), atm)
        print(f"  {atm:<28} {str(c.relative_to(REPO)):<45} rms={rms:.4g} n_empty={n_empty}", flush=True)
        if n_empty == 0 and (best is None or rms < best["rms"]):
            best = {"tree": str(c.relative_to(REPO)), "rms": rms}
    winners[atm] = best
    print(f"  -> winner: {best['tree']}  ({best['rms']:.4g})", flush=True)

print("\n=== cross matrix (rows: optimized on, cols: applied to) ===", flush=True)
mat = np.zeros((N, N))
for i, src in enumerate(ATMS):
    tree = load(winners[src]["tree"])
    for j, tgt in enumerate(ATMS):
        if src == tgt:
            mat[i, j] = winners[src]["rms"]
        else:
            mat[i, j], _ = score(tree, tgt)
    print(f"  row {src} done", flush=True)

diag = np.diag(mat)
ratio = mat / diag[None, :]  # column-normalized: 1.0 on the diagonal

# ---------------------------------------------------------------- artifacts
(OUT / "matrix_rms.json").write_text(
    json.dumps(
        {
            "atms": ATMS,
            "labels": LABELS,
            "winners": winners,
            "matrix_rms": {a: {b: float(mat[i, j]) for j, b in enumerate(ATMS)} for i, a in enumerate(ATMS)},
        },
        indent=1,
    )
)
with open(OUT / "matrix_rms.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["source\\target", *ATMS])
    for i, a in enumerate(ATMS):
        w.writerow([a, *[f"{mat[i, j]:.6g}" for j in range(N)]])

fig, ax = plt.subplots(figsize=(10.6, 8.6), dpi=150)
mat7 = mat / 1e7
im = ax.imshow(mat7, norm=LogNorm(vmin=mat7.min() * 0.95, vmax=mat7.max()), cmap="viridis")
mid = float(np.sqrt(mat7.min() * mat7.max()))
for i in range(N):
    for j in range(N):
        ax.text(
            j,
            i,
            f"{mat7[i, j]:.1f}",
            ha="center",
            va="center",
            fontsize=7.2,
            color="white" if mat7[i, j] > mid else "black",
        )
        if i == j:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.8))
ax.set_xticks(range(N), LABELS, rotation=45, ha="right")
ax.set_yticks(range(N), LABELS)
ax.set_xlabel("applied to (target atmosphere)")
ax.set_ylabel("5-group binning optimized on (source atmosphere)")
ax.set_title(
    "Cross-atmosphere transfer of 5-group opacity binnings\nrms Δ(Q/ρ), units of $10^7$ (red = native optimum)"
)
fig.colorbar(im, ax=ax, label="rms Δ(Q/ρ)  [$10^{7}$]")
fig.tight_layout()
fig.savefig(OUT / "matrix_rms.png")

fig, ax = plt.subplots(figsize=(10.6, 8.6), dpi=150)
im = ax.imshow(ratio, cmap="magma_r", vmin=1.0, vmax=float(np.percentile(ratio, 98)))
for i in range(N):
    for j in range(N):
        ax.text(
            j,
            i,
            f"{ratio[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=7.2,
            color="white" if ratio[i, j] > 0.65 * float(np.percentile(ratio, 98)) else "black",
        )
ax.set_xticks(range(N), LABELS, rotation=45, ha="right")
ax.set_yticks(range(N), LABELS)
ax.set_xlabel("applied to (target atmosphere)")
ax.set_ylabel("5-group binning optimized on (source atmosphere)")
ax.set_title("Foreign/native transfer ratio (each column normalized to its own optimum;\ndiagonal = 1.00)")
fig.colorbar(im, ax=ax, label="rms / target's native rms")
fig.tight_layout()
fig.savefig(OUT / "matrix_ratio.png")

# ---------------------------------------------------------------- summary
print("\n=== winners ===")
for a in ATMS:
    print(f"  {a:<28} {winners[a]['tree']:<45} {winners[a]['rms']:.4g}")
print("\n=== best foreign tiling per target (column) ===")
for j, tgt in enumerate(ATMS):
    foreign = [(ratio[i, j], ATMS[i]) for i in range(N) if i != j]
    r, src = min(foreign)
    print(f"  {tgt:<28} best foreign {src:<28} ratio x{r:.2f}")
print("\n=== row robustness: worst-case transfer ratio of each tiling ===")
for i, src in enumerate(ATMS):
    print(f"  {src:<28} max ratio x{ratio[i].max():.2f}  (median x{np.median(ratio[i]):.2f})")
comp = min((ratio[i].max(), ATMS[i]) for i in range(N))
print(f"\nbest compromise tiling: {comp[1]} (worst case x{comp[0]:.2f} of the target's native)")
print("\nwrote:", *(p.name for p in sorted(OUT.glob("matrix_*"))))
