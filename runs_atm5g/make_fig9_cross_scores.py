#!/usr/bin/env python
"""Regenerate fig9 (cross-score bar chart) from the authoritative re-scored values.

Four bars per leaf cap (2..6), fixed order:
  G2 tree on G2 | G2 tree on K4 | K4 tree on K4 | K4 tree on G2

The G2 rows use cap2_best / cap3_best / cap4_best / best_436 (the cap-5 winner) /
cap6_best; the K4 rows use k4_cap2_best ... k4_cap6_best.  Every value is read from
runs_atm5g/paper_v2.json (the released-tree score table; both families are scored on both
G2_1D and K4_p05), so the figure can never drift from the paper's numbers.

Run from the repo root:  uv run python runs_atm5g/make_fig9_cross_scores.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "overleaf-paper/figures"
SCORES = REPO / "runs_atm5g/paper_v2.json"

CAPS = [2, 3, 4, 5, 6]


def fmt_e(v):
    """1.81e8-style label with each value's natural exponent."""
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


# tree label per cap: G2 family (cap 5 -> best_436) and K4 family.
G2_LABELS = ["cap2_best", "cap3_best", "cap4_best", "best_436", "cap6_best"]
K4_LABELS = [f"k4_cap{c}_best" for c in CAPS]

# (row label, list of (model, label) sources, colour) in bar order.
ROWS = [
    ("G2 tree on G2", [("G2_1D.dat", lb) for lb in G2_LABELS], "tab:blue"),
    ("G2 tree on K4", [("K4_p05.dat", lb) for lb in G2_LABELS], "tab:orange"),
    ("K4 tree on K4", [("K4_p05.dat", lb) for lb in K4_LABELS], "tab:green"),
    ("K4 tree on G2", [("G2_1D.dat", lb) for lb in K4_LABELS], "tab:red"),
]

YTICKS = [3e7, 1e8, 3e8, 1e9]
YTICKLABELS = [r"$3\times10^{7}$", r"$10^{8}$", r"$3\times10^{8}$", r"$10^{9}$"]


def main() -> None:
    scores = json.loads(SCORES.read_text())["scores"]
    tree_file = {lb: f"trees/{lb}.json" for lb in G2_LABELS + K4_LABELS}
    vals = np.array([[scores[tree_file[lb]][model]["rms"] for model, lb in src] for _t, src, _c in ROWS])
    print("rms values read from paper_rescore.json (rows x caps 2..6):")
    for (text, _src, _c), row in zip(ROWS, vals):
        print(f"  {text:<14} " + "  ".join(f"{v:.4e}" for v in row))

    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    x = np.arange(len(CAPS))
    width = 0.2
    offs = (np.arange(len(ROWS)) - (len(ROWS) - 1) / 2.0) * width
    for xi in x:  # alternating light bands between cap groups
        if xi % 2 == 0:
            ax.axvspan(xi - 0.5, xi + 0.5, color="0.94", zorder=0)

    for (text, _src, colour), row, off in zip(ROWS, vals, offs):
        bars = ax.bar(x + off, row, width=width * 0.92, color=colour, label=text, zorder=3, edgecolor="white", lw=0.3)
        # value labels: rotated 90 degrees so every number stays readable at print size
        for rect, v in zip(bars, row):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                v * 1.03,
                fmt_e(v),
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=5.8,
                color="0.15",
                zorder=4,
            )

    ax.set_yscale("log")
    ax.set_ylim(2.5e7, 1.0e9)
    ax.set_yticks(YTICKS)
    ax.set_yticklabels(YTICKLABELS)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in CAPS])
    ax.set_xlim(-0.5, len(CAPS) - 0.5)
    ax.set_xlabel("leaf cap")
    ax.set_ylabel("rms")
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="y", color="0.85", lw=0.5)
    ax.grid(True, which="minor", axis="y", color="0.93", lw=0.35)
    ax.tick_params(axis="both", which="both", labelsize=7.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=6.6,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.4,
        handletextpad=0.5,
    )
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)

    fig.savefig(OUT / "fig9_cross_scores.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig9_cross_scores.pdf")


if __name__ == "__main__":
    main()
