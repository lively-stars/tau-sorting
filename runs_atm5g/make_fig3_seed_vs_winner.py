#!/usr/bin/env python
"""Regenerate fig3 (seed vs campaign winner) for the paper.

Both cases are scored with qrad_core.score_binning at the campaign's logged
smooth window 7 (NOT the 15 used for the re-scored paper numbers), on model
G2_1D.dat, over the full scored window log10 tau_Ross in [-5, 3]:

    seed    qrad_optimize.staged_seed_tree((-0.63, 7.0), (3.0, 5.0), 3)
            -- the three-group tau-only seed with cuts at 1.87 / 2.87
    winner  trees/seed5g_3.json -- the campaign sweep winner

Two stacked panels sharing x = log10 tau_Ross: Q/rho for the full-ODF
reference + both cases, and (Q - Q_full)/rho for both cases.  The legend
carries the two rms values measured in the window.

This script loads the ODF (~10+ GB); only run it when no other ODF-loading
process is active.  Use --use-cache to re-render the figure from the cached
curves written by a previous run (no ODF load).

Run from the repo root:  uv run python runs_atm5g/make_fig3_seed_vs_winner.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "overleaf-paper/figures"
CACHE = REPO / "runs_atm5g/fig3_seed_vs_winner_cache.npz"
MODEL = "G2_1D.dat"
WINDOW = (-5.0, 3.0)
SMOOTH = 7  # the campaign's logged setting (fig2 uses the re-scored 15)

# (cache key, legend text, colour)
CASES = [
    ("seed", r"three-group $\tau$-only seed", "tab:orange"),
    ("winner", "campaign winner", "tab:green"),
]

# Top-panel draw order / widths: the seed is drawn as a wide band first, the
# campaign winner (which hugs the full-ODF curve to ~1 px) narrower on top, and
# the black reference thinnest last -- every legend colour stays visible.
TOP_ORDER = ["seed", "winner"]
TOP_LW = {"seed": 3.2, "winner": 2.6}
LW_FULL = 1.3


def fmt_sci(v: float) -> str:
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


def tex_sci(v: float) -> str:
    m, e = f"{v:.2e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def compute() -> dict:
    sys.path.insert(0, str(REPO))
    import qrad_core as qc
    import qrad_optimize as qo

    t0 = time.time()
    seed = qo.staged_seed_tree((-0.63, 7.0), (3.0, 5.0), 3)
    r_seed = qc.score_binning(None, None, None, MODEL, binning_tree=seed, window=WINDOW, smooth_window=SMOOTH)
    r_win = qc.score_binning(
        None,
        None,
        None,
        MODEL,
        binning_tree=json.loads((REPO / "trees/seed5g_3.json").read_text()),
        window=WINDOW,
        smooth_window=SMOOTH,
    )
    print(f"two score_binning calls took {time.time() - t0:.1f} s")
    data = {
        "ltau": np.asarray(r_seed["ltau"], float),
        "rho": np.asarray(r_seed["rho"], float),
        "q_full": np.asarray(r_seed["q_full"], float),
        "q_seed": np.asarray(r_seed["q"], float),
        "q_winner": np.asarray(r_win["q"], float),
        "rms_seed": float(r_seed["rms"]),
        "rms_winner": float(r_win["rms"]),
    }
    assert np.array_equal(np.asarray(r_win["ltau"], float), data["ltau"])
    np.savez(CACHE, **data)
    print("cached curves ->", CACHE)
    return data


def load() -> dict:
    d = np.load(CACHE)
    return {k: d[k] for k in d.files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--use-cache", action="store_true", help="re-render from the cached curves (no ODF load)")
    args = ap.parse_args()
    d = load() if args.use_cache else compute()

    ltau, rho = d["ltau"], d["rho"]
    q_full = d["q_full"]
    win = (ltau >= min(WINDOW)) & (ltau <= max(WINDOW))
    print(f"window mask: {win.sum()} of {ltau.size} depth points in log10 tau_Ross {list(WINDOW)}")

    rms = {}
    rms["seed"] = float(np.sqrt(np.mean(((d["q_seed"] - q_full) / rho)[win] ** 2)))
    rms["winner"] = float(np.sqrt(np.mean(((d["q_winner"] - q_full) / rho)[win] ** 2)))
    for key, _text, _c in CASES:
        print(
            f"{key:<7} score rms={fmt_sci(float(d['rms_' + key]))}  "
            f"curve rms={fmt_sci(rms[key])}  ratio={rms[key] / float(d['rms_' + key]):.4f}"
        )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.6, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.08}
    )

    # ---- top panel: Q/rho ------------------------------------------------------
    # binned cases first (thick colour bands), then the thin black reference.
    by_key = {c[0]: c for c in CASES}
    h_binned = {}
    for key in TOP_ORDER:
        _k, text, colour = by_key[key]
        (h_binned[key],) = ax1.plot(
            ltau[win],
            (d["q_" + key] / rho)[win],
            "-",
            color=colour,
            lw=TOP_LW[key],
            zorder=4,
            label=f"{text} ({tex_sci(rms[key])})",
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
    top_max = max((d["q_" + key] / rho)[win].max() for key, *_ in CASES) * 1.18
    ax1.set_ylim((q_full / rho)[win].min() * 1.08, top_max)

    # ---- bottom panel: residual ------------------------------------------------
    for key, text, colour in CASES:
        ax2.plot(ltau[win], ((d["q_" + key] - q_full) / rho)[win], "-", color=colour, lw=1.6, label=text, zorder=4)
    ax2.axvline(0.0, ls=":", color="0.35", lw=1.0, zorder=1)
    ax2.axhline(0.0, ls=":", color="0.35", lw=1.0, zorder=1)
    ax2.set_ylabel(r"$(Q-Q_\mathrm{full})/\rho$ [erg/g/s]")
    ax2.set_xlabel(r"$\log_{10}\tau_\mathrm{Ross}$")
    ax2.set_xlim(*WINDOW)
    ax2.tick_params(labelsize=10)

    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="0.92", lw=0.6)
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.yaxis.get_major_formatter().set_powerlimits((0, 0))
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

    fig.align_ylabels([ax1, ax2])
    fig.savefig(OUT / "fig3_qrad_before_after.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig3_qrad_before_after.png")


if __name__ == "__main__":
    main()
