"""Paper-style two-panel version of the 12-atmosphere cap-5 transfer matrix (fig10).

Renders the current runs_atm5g/matrix/matrix_rms.json (post cross-seed rebuild) as a single
two-panel PDF into both the paper and overleaf figure directories. Pure re-render, no scoring.

Font sizes are chosen for inclusion at \\hsize (the whole figure shrinks by roughly 40%), so
the effective annotation size lands near 6 pt in print.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[2]
M = json.load(open(REPO / "runs_atm5g/matrix/matrix_rms_v2.json"))
ATMS, LABELS = M["atms"], M["labels"]
mat = np.array([[M["matrix_rms"][a][b] for b in ATMS] for a in ATMS])
ratio = mat / np.diag(mat)[None, :]
N = len(ATMS)


def fmt2(v):
    """At most two digits: A.B below ten, AB from ten up (never AB.C)."""
    return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}"


fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=200)

ax = axes[0]
mat7 = mat / 1e7
im = ax.imshow(mat7, norm=LogNorm(vmin=mat7.min() * 0.95, vmax=mat7.max()), cmap="viridis")
for i in range(N):
    for j in range(N):
        ax.text(
            j,
            i,
            fmt2(mat7[i, j]),
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            path_effects=[pe.withStroke(linewidth=3.0, foreground="black")],
        )
        if i == j:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.6))
ax.set_xticks(range(N), LABELS, rotation=45, ha="right", fontsize=10.5)
ax.set_yticks(range(N), LABELS, fontsize=10.5)
ax.set_xlabel("applied to (target atmosphere)", fontsize=11.5)
ax.set_ylabel("optimized on (source atmosphere)", fontsize=11.5)
ax.set_title(r"rms $\Delta(Q/\rho)$, units of $10^{7}$", fontsize=11.5)
fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=9.5)

ax = axes[1]
im = ax.imshow(ratio, cmap="magma_r", vmin=1.0, vmax=float(np.percentile(ratio, 98)))
for i in range(N):
    for j in range(N):
        ax.text(
            j,
            i,
            fmt2(ratio[i, j]),
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            path_effects=[pe.withStroke(linewidth=3.0, foreground="black")],
        )
ax.set_xticks(range(N), LABELS, rotation=45, ha="right", fontsize=10.5)
ax.set_yticks(range(N), LABELS, fontsize=10.5)
ax.set_xlabel("applied to (target atmosphere)", fontsize=11.5)
ax.set_title("rms / column native optimum", fontsize=11.5)
fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=9.5)

fig.tight_layout()
for out in [
    REPO / "overleaf-paper/figures/fig10_cross_matrix.pdf",
]:
    fig.savefig(out)
    print("wrote", out)
