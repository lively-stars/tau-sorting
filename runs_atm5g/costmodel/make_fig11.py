#!/usr/bin/env python
"""Render fig11 (the cost profile of one optimizer evaluation) for the paper.

Reads `runs_atm5g/costmodel/cost_profile.json` (produced by `profile_eval.py`) and
draws the two panels the paper's cost discussion needs:

  (a) where the time of one evaluation goes -- the stage-level cumulative times
      with their shares, measured by wrapping the six functions the pipeline calls;
  (b) how the cost of one evaluation depends on the number of concurrent searches
      (the band averaging streams ~0.5 GB of gathered ODF data per evaluation, so
      the machine is memory-bandwidth bound).

House style: matplotlib, PDF, one-column width (88 mm), 5-6 pt fonts at final size.
Every number in the panels is taken from the JSON, so the figure cannot drift from
the measurement.

Run from the repo root:  uv run python runs_atm5g/costmodel/make_fig11.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "runs_atm5g" / "costmodel" / "cost_profile.json"
OUT = REPO / "overleaf-paper" / "figures" / "fig11_cost_profile.pdf"

# (stage key, label, colour) in the order the stages run. The transfer solve is
# listed separately as the row it sits in ("of which").
STAGE_ROWS = [
    ("assign", "assign", "tab:gray"),
    ("sort", "sort", "tab:gray"),
    ("split", "split", "tab:gray"),
    ("band_average", "band avg. (ODF)", "tab:blue"),
    ("rte", "RTE (interp+solve)", "tab:orange"),
    ("solve_rte", "of which: solve", "tab:red"),
    ("residual_and_overhead", "residual", "tab:gray"),
]


def main() -> None:
    data = json.loads(DATA.read_text())
    stages = data["stage_breakdown"]["stages"]
    total = data["stage_breakdown"]["seconds_per_eval_mean"]
    conc = data["concurrency"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(3.2, 2.2), dpi=300)

    # ---------------- (a) stage breakdown ----------------
    labels = [lbl for _k, lbl, _c in STAGE_ROWS]
    values_ms = [1000.0 * stages[k]["seconds_per_eval"] for k, _l, _c in STAGE_ROWS]
    shares = [stages[k]["share_percent"] for k, _l, _c in STAGE_ROWS]
    colors = [c for _k, _l, c in STAGE_ROWS]
    y = np.arange(len(labels))[::-1]
    xmax = max(values_ms) * 1.12
    ax0.barh(y, values_ms, color=colors, height=0.6, zorder=3)
    for yi, v, s, c in zip(y, values_ms, shares, colors):
        if v > 0.28 * xmax:  # long bar: label inside
            ax0.text(
                v - 0.015 * xmax,
                yi,
                f"{v:.0f} ms ({s:.0f} %)",
                va="center",
                ha="right",
                fontsize=5.2,
                color="white",
                zorder=5,
            )
        else:
            ax0.text(
                v + 0.015 * xmax,
                yi,
                f"{v:.1f} ms ({s:.1f} %)",
                va="center",
                ha="left",
                fontsize=5.2,
                color=c if c != "tab:gray" else "0.15",
                zorder=5,
            )
    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=5.4)
    ax0.set_xlim(0, xmax)
    ax0.set_ylim(-0.7, len(labels) - 0.3)
    ax0.set_xlabel(f"time per evaluation (ms), total {1000 * total:.0f}", fontsize=5.6)
    ax0.set_title("(a) where an evaluation goes", fontsize=6.2, pad=3)
    ax0.grid(True, axis="x", color="0.88", lw=0.4)
    ax0.set_axisbelow(True)
    ax0.tick_params(axis="both", which="both", labelsize=5.0, length=2)
    for sp in ax0.spines.values():
        sp.set_linewidth(0.6)

    # ---------------- (b) load dependence ----------------
    nproc = [c["processes"] for c in conc]
    med = [c["seconds_per_eval_median"] for c in conc]
    mean = [c["seconds_per_eval_mean"] for c in conc]
    base = med[0]
    bars = ax1.bar(nproc, med, width=0.5, color="tab:blue", zorder=3)
    for rect, m, mu in zip(bars, med, mean):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            m + 0.012,
            f"{m:.3f} s",
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=5.2,
            color="0.15",
            zorder=5,
        )
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            0.5 * m,
            f"x{m / base:.2f}",
            rotation=90,
            ha="center",
            va="center",
            fontsize=5.2,
            color="white",
            zorder=5,
        )
        # the mean as a dash on the bar
        ax1.plot(
            [rect.get_x() + 0.06, rect.get_x() + rect.get_width() - 0.06],
            [mu, mu],
            color="0.15",
            lw=1.1,
            zorder=6,
        )
    ax1.set_xticks(nproc)
    ax1.set_xlim(min(nproc) - 0.55, max(nproc) + 0.55)
    ax1.set_ylim(0, max(med) * 1.45)
    ax1.set_xlabel("concurrent processes", fontsize=5.6)
    ax1.set_ylabel("seconds per evaluation", fontsize=5.6)
    ax1.set_title("(b) cost under load", fontsize=6.2, pad=3)
    ax1.grid(True, axis="y", color="0.88", lw=0.4)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="both", which="both", labelsize=5.0, length=2)
    ax1.text(
        0.02,
        0.97,
        "bar: median   dash: mean",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=4.8,
        color="0.3",
    )
    for sp in ax1.spines.values():
        sp.set_linewidth(0.6)

    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
