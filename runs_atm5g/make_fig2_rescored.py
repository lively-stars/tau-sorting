#!/usr/bin/env python
"""Regenerate fig2 (Q_rad comparison) with the re-scored, unified nomenclature.

Two stacked panels sharing x = log10(tau_Ross) in [-5, 3] (increasing to the right):
  top     Q/rho for the full-ODF reference, the grey baseline, the campaign winner
          (seed5g_3), the verification best (best_436) and the cap-4 ladder floor;
          the binned cases are thick colour bands (staggered widths) with the thin
          black reference drawn on top, so every legend colour stays visible.
  bottom  (Q - Q_full)/rho for the four binned cases.

All curves come from runs_atm5g/paper_rescore_curves.npz (produced by
runs_atm5g/paper_rescore.py at the present defaults: smooth window 15, window
[-5, 3]).  The rms in the legend is recomputed from the curves inside the window
and cross-checked against runs_atm5g/paper_rescore.json.

Run from the repo root:  uv run python runs_atm5g/make_fig2_rescored.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "overleaf-paper/figures"
CURVES = REPO / "runs_atm5g/paper_rescore_curves.npz"
SCORES = REPO / "runs_atm5g/paper_v2.json"
WINDOW = (-5.0, 3.0)

# (npz key, score label, legend text, colour) in plotting / legend order.
CASES = [
    ("q_gray", None, "grey", "tab:blue"),
    ("q_seed5g_3", "seed5g_3", "campaign winner", "tab:green"),
    ("q_best_436", "best_436", "verification best", "tab:red"),
    ("q_cap4_best", "cap4_best", "cap-4 floor", "tab:purple"),
]

# Top-panel draw order and per-case linewidths.  The binned cases are drawn first
# as thick colour bands and the black 'full' reference thin on top of them.  The
# nominal width is ~2.6, but the campaign winner and the verification best agree
# to ~1.6 px along the whole window: at equal widths the earlier one would vanish
# completely under the later one.  The staggered widths (2.2-3.2) keep every
# legend colour visible as a band around the black reference.
TOP_ORDER = ["q_gray", "q_cap4_best", "q_seed5g_3", "q_best_436"]
TOP_LW = {"q_gray": 2.6, "q_cap4_best": 3.2, "q_seed5g_3": 2.8, "q_best_436": 2.2}
LW_FULL = 1.3


def fmt_sci(v: float) -> str:
    """4.64e7-style short scientific notation for the printed report."""
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


def tex_sci(v: float) -> str:
    """mathtext $4.64\\times10^{7}$ for the legend labels."""
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def main() -> None:
    d = np.load(CURVES)
    ltau, rho = d["ltau"], d["rho"]
    q_full = d["q_full"]
    win = (ltau >= min(WINDOW)) & (ltau <= max(WINDOW))

    data = json.loads(SCORES.read_text())
    scores = {lb: data["scores"][f"trees/{lb}.json"]["G2_1D.dat"] for lb in ("cap4_best", "seed5g_3", "best_436")}
    print(f"window mask: {win.sum()} of {ltau.size} depth points in log10 tau_Ross {list(WINDOW)}")

    # rms of every binned case inside the window, recomputed from the curves.
    rms = {}
    for key, label, _text, _c in CASES:
        resid = (d[key] - q_full) / rho
        rms[key] = float(np.sqrt(np.mean(resid[win] ** 2)))
    # the grey baseline rms is tabulated separately in the re-score json.
    grey_json = 7.419018885312772e8  # G2 single-mean baseline (unchanged by binning)
    print(f"grey       curve rms={fmt_sci(rms['q_gray'])}   json rms={fmt_sci(grey_json)}")
    for key, label, _text, _c in CASES[1:]:
        j = scores[label]["rms"]
        print(f"{label:<10} curve rms={fmt_sci(rms[key])}   json rms={fmt_sci(j)}   ratio={rms[key] / j:.4f}")
    assert abs(rms["q_gray"] / grey_json - 1) < 5e-3, "grey rms from curves disagrees with the json"

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.08}
    )

    # ---- top panel: Q/rho ------------------------------------------------------
    # binned cases first (thick colour bands), then the thin black reference.
    by_key = {c[0]: c for c in CASES}
    h_binned = {}
    for key in TOP_ORDER:
        _k, _label, text, colour = by_key[key]
        (h_binned[key],) = ax1.plot(
            ltau[win],
            (d[key] / rho)[win],
            "-",
            color=colour,
            lw=TOP_LW[key],
            label=f"{text} ({tex_sci(rms[key])})",
            zorder=4,
        )
    (h_full,) = ax1.plot(ltau[win], (q_full / rho)[win], "-", color="black", lw=LW_FULL, zorder=5, label="full")
    ax1.axvline(0.0, ls=":", color="0.35", lw=1.0, zorder=1)
    ax1.set_ylabel(r"$Q/\rho$ [erg/g/s]")
    ax1.legend(
        handles=[h_full, *(h_binned[c[0]] for c in CASES)],
        loc="lower left",
        fontsize=8.5,
        framealpha=0.95,
        handlelength=1.8,
        borderpad=0.4,
    )
    ax1.tick_params(labelsize=10)
    top_max = max((d[key] / rho)[win].max() for key, *_ in CASES) * 1.18
    ax1.set_ylim((q_full / rho)[win].min() * 1.08, top_max)

    # ---- bottom panel: residual ------------------------------------------------
    for key, _label, text, colour in CASES:
        ax2.plot(ltau[win], ((d[key] - q_full) / rho)[win], "-", color=colour, lw=1.6, label=text, zorder=4)
    ax2.axvline(0.0, ls=":", color="0.35", lw=1.0, zorder=1)
    ax2.axhline(0.0, ls=":", color="0.35", lw=1.0, zorder=1)
    ax2.set_ylabel(r"$(Q-Q_\mathrm{full})/\rho$ [erg/g/s]")
    ax2.set_xlabel(r"$\log_{10}\tau_\mathrm{Ross}$")
    ax2.set_xlim(*WINDOW)
    ax2.tick_params(labelsize=10)

    # ---- cosmetics -------------------------------------------------------------
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="0.92", lw=0.6)
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.yaxis.get_major_formatter().set_powerlimits((0, 0))
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(OUT / "fig2_qrad_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig2_qrad_comparison.png")


if __name__ == "__main__":
    main()
