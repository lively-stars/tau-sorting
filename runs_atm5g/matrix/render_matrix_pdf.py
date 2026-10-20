#!/usr/bin/env python
"""Render runs_atm5g/matrix/matrix_rms.json as a 2-page PDF (raw rms + foreign/native ratio).

Pure re-render — no scoring, no ODF access. Rerun after a matrix rebuild to refresh the PDF.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
M = json.load(open(OUT / "matrix_rms.json"))
ATMS, LABELS = M["atms"], M["labels"]
mat = np.array([[M["matrix_rms"][a][b] for b in ATMS] for a in ATMS])
diag = np.diag(mat)
ratio = mat / diag[None, :]
N = len(ATMS)

with PdfPages(OUT / "matrix.pdf") as pdf:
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
    pdf.savefig(fig)
    plt.close(fig)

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
    pdf.savefig(fig)
    plt.close(fig)

print("wrote", OUT / "matrix.pdf")
