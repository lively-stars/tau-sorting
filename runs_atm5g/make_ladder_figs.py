"""Regenerate the cap-ladder figures fig7 (G2) and fig8 (K4) for the paper.

Both figures are vertical stacks: the top panel is the best rms versus leaf cap,
and below it one wide tau-lambda tiling panel per cap (identical layout in both
figures).  Data and tilings come from trees/ (committed); the rms values are the
re-scored ones from runs_atm5g/paper_rescore.json (smooth window 15, window
log10 tau_Ross in [-5, 3]) -- the cap-5 panel is the true cap-5 best (best_436),
not the campaign sweep winner.

Leaf numbers are 1..N in lo-before-hi DFS pre-order (tausort._iter_leaf_rects),
the canonical group order.  Labels always sit inside the axes: regular leaves get
the number centred, thin leaves (height < THIN tau units) get theirs inside the
strip itself at a staggered x offset from the leaf's left edge (the lower leaf of
a vertically adjacent pair at llo + 0.25, the upper one at llo + 0.65), in a
smaller font and without a white halo.  Every placement is checked against the
cut segments and against the other labels (none may overlap); unresolved
collisions are reported on stdout.

Run:  uv run python runs_atm5g/make_ladder_figs.py
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "overleaf-paper/figures"
sys.path.insert(0, str(REPO))

from tausort import _iter_leaf_rects  # noqa: E402

# tab20 palette, cycled per leaf (0-based), matching the original figures.
PALETTE = [plt.cm.tab20(i) for i in range(6)]

CAPS = [2, 3, 4, 5, 6]

# Re-scored rms (paper_rescore.json).  Cap 5 of the G2 ladder is best_436.
G2_RMS = [1.8092e8, 1.2391e8, 9.9805e7, 4.0399e7, 4.3687e7]
G2_TREES = [
    "runs_atm5g/released_trees/trees__cap2_best.json",
    "runs_atm5g/released_trees/trees__cap3_best.json",
    "runs_atm5g/released_trees/trees__cap4_best.json",
    "runs_atm5g/released_trees/trees__best_436.json",  # cap-5 winner (verification seed 1)
    "runs_atm5g/released_trees/trees__cap6_best.json",
]

# K4 native ladder (fig8).
K4_RMS = [1.0880e8, 9.6027e7, 7.8507e7, 2.9636e7, 2.8937e7]
K4_TREES = [
    "runs_atm5g/released_trees/trees__k4_cap2_best.json",
    "runs_atm5g/released_trees/trees__k4_cap3_best.json",
    "runs_atm5g/released_trees/trees__k4_cap4_best.json",
    "runs_atm5g/released_trees/trees__k4_cap5_best.json",
    "runs_atm5g/released_trees/trees__k4_cap6_best.json",
]

THIN = 1.2  # tau units: leaves thinner than this get an inside staggered label
FS_LEAF = 7.5  # regular leaf-number font size
FS_THIN = 6.5  # thin-leaf font size (strips thinner than ~1.1 tau units)
FS_THIN_TALL = 7.5  # thin-but-tall strips (1.1 <= h < THIN)
FS_TITLE = 9.0
STAG_LO = 0.25  # x offset (lambda units from llo) for the lower of a stacked pair
STAG_HI = 0.65  # x offset for the upper strip of a stacked pair
PAD = 0.03  # extra padding (data units) around the estimated text boxes
PAD_THIN = 0.01  # tighter padding for the ink-based thin-label boxes
BIAS_PT = 0.8  # the va='center' anchor sits ~0.8 pt below the ink centre (digits)

# Figure geometry.  The float must fit the A&A single-column text block: the
# saved (tight-bbox) PDFs are kept <= 780 pt tall and ~317 pt wide.  FIG_H and
# HSPACE are tuned together so the tiling panels keep their previous height
# (and therefore the same label geometry) while the inter-panel gaps shrink.
FIG_W = 4.0
FIG_H = 10.7
HSPACE = 0.42
# The top data panel's tick labels + 'leaf cap' xlabel share their lower gap with
# the cap-2 title, so that first gap needs more room than the tiling ones: lift
# the data panel's bottom edge by this many inches (its top edge stays put, so
# the saved PDF height is unchanged).
AX0_LIFT_IN = 0.19


def fmt_e(v):
    """1.81e8-style short scientific notation (no + , no leading zero)."""
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


def walk_tree(node, rect, leaves, segs):
    """Collect leaf rects (DFS pre-order) and every cut segment as ((l0,t0),(l1,t1))."""
    if node.get("leaf"):
        leaves.append(rect)
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "tau":
        segs.append(((llo, at), (lhi, at)))
        walk_tree(node["lo"], (tlo, at, llo, lhi), leaves, segs)
        walk_tree(node["hi"], (at, thi, llo, lhi), leaves, segs)
    else:
        segs.append(((at, tlo), (at, thi)))
        walk_tree(node["lo"], (tlo, thi, llo, at), leaves, segs)
        walk_tree(node["hi"], (tlo, thi, at, lhi), leaves, segs)


def _boxes_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _box_hits_segments(box, segs):
    for (sx0, sy0), (sx1, sy1) in segs:
        seg_box = (min(sx0, sx1), min(sy0, sy1), max(sx0, sx1), max(sy0, sy1))
        if _boxes_overlap(box, seg_box):
            return seg_box
    return None


def _lift_top_panel(ax0):
    """Widen the gap under the top data panel (see AX0_LIFT_IN): raise its bottom
    edge so its tick labels + xlabel clear the cap-2 title below."""
    p = ax0.get_position()
    lift = AX0_LIFT_IN / FIG_H
    ax0.set_position([p.x0, p.y0 + lift, p.width, p.height - lift])


def draw_tiling(ax, tree_path, title, collisions=None):
    """One tau-lambda tiling panel: x = log10 lambda, y = -log10 tau."""
    tree = json.load(open(REPO / tree_path))
    rect0 = (*tree["window_tau"], *tree["window_lam"])
    rects = list(_iter_leaf_rects(tree["root"], rect0))
    segs = []
    walk_tree(tree["root"], rect0, [], segs)
    l0, l1 = tree["window_lam"]
    t0, t1 = tree["window_tau"]

    for i, (tlo, thi, llo, lhi) in enumerate(rects):
        ax.add_patch(
            Rectangle(
                (llo, tlo),
                lhi - llo,
                thi - tlo,
                facecolor=PALETTE[i % len(PALETTE)],
                edgecolor="black",
                lw=1.0,
            )
        )

    ax.set_xlim(l0, l1)
    ax.set_ylim(t0, t1)
    ax.set_xticks([3.0, 3.5, 4.0, 4.5, 5.0])
    ax.set_xticklabels(["3.0", "3.5", "4.0", "4.5", "5.0"])
    ax.set_yticks([0, 5])
    ax.set_title(title, fontsize=FS_TITLE, pad=3)
    ax.tick_params(labelsize=8)
    ax.set_ylabel(r"$-\log_{10}\tau$", fontsize=8, labelpad=1.5)

    # -- label geometry: text size converted to data units ---------------------
    fig = ax.figure
    pos = ax.get_position()
    fig_w, fig_h = fig.get_size_inches()
    ax_w_in, ax_h_in = pos.width * fig_w, pos.height * fig_h
    x_per_in = (l1 - l0) / ax_w_in
    y_per_in = (t1 - t0) / ax_h_in

    def text_units(s, fs):
        """Approximate (width, height) of the drawn text in data units, padded
        (regular leaves; deliberately conservative)."""
        w = 0.62 * fs / 72.0 * max(len(s), 1.0) * x_per_in + 2 * PAD
        h = 1.00 * fs / 72.0 * y_per_in + 2 * PAD
        return w, h

    def text_units_thin(s, fs):
        """Ink-based box for thin-leaf digits (measured glyph height ~0.72 em),
        padded only slightly so it still fits inside the thinnest strips."""
        w = 0.60 * fs / 72.0 * max(len(s), 1.0) * x_per_in + 2 * PAD_THIN
        h = 0.72 * fs / 72.0 * y_per_in + 2 * PAD_THIN
        return w, h

    # thin leaves (h < THIN) get their number *inside* the strip at a staggered
    # x offset from llo; vertically adjacent thin leaves with the same lambda
    # range take the lower/upper offsets so their labels never share a column.
    thin_stack = {}
    thin_idx = [i for i, r in enumerate(rects) if r[1] - r[0] < THIN]
    for i in thin_idx:
        ri = rects[i]
        for j in thin_idx:
            rj = rects[j]
            if rj[0] == ri[1] and abs(rj[2] - ri[2]) < 1e-9 and abs(rj[3] - ri[3]) < 1e-9:
                thin_stack[i] = STAG_LO  # lower strip of a stacked pair
                thin_stack[j] = STAG_HI  # upper strip
    bias = BIAS_PT / 72.0 * y_per_in  # ink centre sits above the va='center' anchor

    placements = []  # (txt, x, y, fs, stroke, box)
    for i, (tlo, thi, llo, lhi) in enumerate(rects):
        txt = str(i + 1)
        ymid = 0.5 * (tlo + thi)
        if thi - tlo < THIN:
            # --- thin strip: label inside the leaf at a staggered x ------------
            fs = FS_THIN if thi - tlo < 1.1 else FS_THIN_TALL
            # very thin strips (a released root can leave one) need a smaller
            # font so the digit's ink box still fits inside the strip
            fs_fit = 0.90 * (thi - tlo) / (0.72 * y_per_in) * 72.0
            fs = max(4.0, min(fs, fs_fit))
            w_u, h_u = text_units_thin(txt, fs)
            offs = [thin_stack.get(i, STAG_LO)] + [o for o in (STAG_LO, STAG_HI) if o != thin_stack.get(i, STAG_LO)]
            candidates = []
            for off in offs:
                x = llo + off
                if x - w_u / 2 >= llo and x + w_u / 2 <= lhi and ymid - h_u / 2 >= tlo and ymid + h_u / 2 <= thi:
                    candidates.append(x)
            chosen = None
            for x in candidates:
                box = (x - w_u / 2, ymid - h_u / 2, x + w_u / 2, ymid + h_u / 2)
                if any(_boxes_overlap(box, p[-1]) for p in placements):
                    continue
                if _box_hits_segments(box, segs):
                    continue
                chosen = (x, box)
                break
            if chosen is None:  # report and fall back to the first staggered slot
                if collisions is not None:
                    collisions.append(f"{title}: label {txt} has no collision-free inside slot")
                x = candidates[0] if candidates else llo + STAG_LO
                chosen = (x, (x - w_u / 2, ymid - h_u / 2, x + w_u / 2, ymid + h_u / 2))
            # anchor placed so the glyph ink centres on the leaf's mid-line
            # (va='center' puts the digit ink slightly above the anchor, so the
            # anchor goes below ymid in these inverted-tau data coordinates)
            placements.append((txt, chosen[0], ymid + bias, fs, False, chosen[1]))
            continue
        # --- regular leaf: centred, unchanged, with a vertical fallback ladder --
        fs = FS_LEAF
        w_u, h_u = text_units(txt, fs)
        xa = 0.5 * (llo + lhi)
        y_lo, y_hi = tlo + h_u / 2, thi - h_u / 2
        step = max(0.2, 0.5 * h_u)
        cands = []
        for k in range(0, 10):
            for sgn in (0,) if k == 0 else (1, -1):
                y = ymid + sgn * k * step
                if y_lo - 1e-9 <= y <= y_hi + 1e-9 and (not cands or abs(y - cands[-1]) > 1e-6):
                    cands.append(y)
        chosen = None
        for y in cands:
            box = (xa - w_u / 2, y - h_u / 2, xa + w_u / 2, y + h_u / 2)
            if box[1] < t0 + PAD or box[3] > t1 - PAD:
                continue
            if any(_boxes_overlap(box, p[-1]) for p in placements):
                continue
            if _box_hits_segments(box, segs):
                continue
            chosen = (xa, y, box)
            break
        if chosen is None:  # fall back to the plain centre slot
            if collisions is not None:
                collisions.append(f"{title}: label {txt} has no collision-free slot")
            y = cands[0]
            chosen = (xa, y, (xa - w_u / 2, y - h_u / 2, xa + w_u / 2, y + h_u / 2))
        placements.append((txt, chosen[0], chosen[1], fs, True, chosen[2]))

    for txt, x, y, fs, stroke, box in placements:
        kw = {"path_effects": [pe.withStroke(linewidth=0.7, foreground="white")]} if stroke else {}
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color="black", zorder=6, clip_on=False, **kw)
        if collisions is not None:
            seg = _box_hits_segments(box, segs)
            if seg is not None:
                collisions.append(f"{title}: label {txt} touches cut segment {seg}")

    # -- report label-label overlaps ------------------------------------------
    if collisions is not None:
        for i, (txt, *_, box) in enumerate(placements):
            for txt2, *_, box2 in placements[i + 1 :]:
                if _boxes_overlap(box, box2):
                    collisions.append(f"{title}: label {txt} overlaps label {txt2}")


def build_fig7():
    collisions = []
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.135, right=0.995, top=0.985, bottom=0.042)
    gs = fig.add_gridspec(6, 1, height_ratios=[1.1, 1, 1, 1, 1, 1], hspace=HSPACE)

    ax0 = fig.add_subplot(gs[0])
    _lift_top_panel(ax0)
    ax0.plot(CAPS, G2_RMS, "o", color="#1f77b4", ms=4.5)
    # Straight-line fit in log space over caps 2-5 only (cap 6 breaks the trend).
    fit = np.polyfit(CAPS[:4], np.log10(G2_RMS[:4]), 1)
    xf = np.linspace(2.0, 5.0, 60)
    ax0.plot(xf, 10 ** np.polyval(fit, xf), "--", color="#ff7f0e", lw=1.2)
    ax0.set_yscale("log")
    ax0.set_yticks([3e7, 4e7, 6e7, 1e8, 2e8])
    ax0.set_yticklabels(
        [r"$3\times10^{7}$", r"$4\times10^{7}$", r"$6\times10^{7}$", r"$1\times10^{8}$", r"$2\times10^{8}$"]
    )
    ax0.set_xlim(1.6, 6.4)
    ax0.set_ylim(2.7e7, 2.35e8)
    ax0.set_xlabel("leaf cap")
    ax0.set_ylabel(r"rms $\Delta(Q/\rho)$", fontsize=8)
    ax0.tick_params(labelsize=8)
    # note in the empty lower-left corner; the fit spans the upper-left only
    ax0.text(
        0.03,
        0.05,
        "dashed: fit to caps 2-5\ncap 6 breaks the trend",
        transform=ax0.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
    )

    for i, (cap, tree, rms) in enumerate(zip(CAPS, G2_TREES, G2_RMS)):
        ax = fig.add_subplot(gs[i + 1])
        draw_tiling(ax, tree, f"cap {cap}: {fmt_e(rms)}", collisions=collisions)
        if i == len(CAPS) - 1:
            ax.set_xlabel(r"$\log_{10}\lambda$", fontsize=8.5)

    fig.savefig(OUT / "fig7_cap_ladder.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig7_cap_ladder.pdf")
    return collisions


def build_fig8():
    collisions = []
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.135, right=0.995, top=0.985, bottom=0.042)
    gs = fig.add_gridspec(6, 1, height_ratios=[1.1, 1, 1, 1, 1, 1], hspace=HSPACE)

    ax0 = fig.add_subplot(gs[0])
    _lift_top_panel(ax0)
    ax0.plot(CAPS, K4_RMS, "-o", color="#1f5fa8", lw=1.5, ms=4.5, label="K4 native best")
    ax0.plot(CAPS, G2_RMS, "--s", color="#888888", lw=1.5, ms=4.5, label="G2 native best")
    ax0.set_yscale("log")
    ax0.set_yticks([3e7, 4e7, 6e7, 1e8, 2e8])
    ax0.set_yticklabels(
        [r"$3\times10^{7}$", r"$4\times10^{7}$", r"$6\times10^{7}$", r"$1\times10^{8}$", r"$2\times10^{8}$"]
    )
    ax0.set_xlim(1.6, 6.4)
    ax0.set_ylim(2.45e7, 2.4e8)
    ax0.set_xlabel("leaf cap")
    ax0.set_ylabel("rms", fontsize=8)
    ax0.legend(loc="lower left", fontsize=7.5, framealpha=0.95)
    ax0.tick_params(labelsize=8)

    for i, (cap, tree, rms) in enumerate(zip(CAPS, K4_TREES, K4_RMS)):
        ax = fig.add_subplot(gs[i + 1])
        draw_tiling(ax, tree, f"cap {cap}: {fmt_e(rms)}", collisions=collisions)
        if i == len(CAPS) - 1:
            ax.set_xlabel(r"$\log_{10}\lambda$", fontsize=8.5)

    fig.savefig(OUT / "fig8_k4_ladder.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "fig8_k4_ladder.pdf")
    return collisions


if __name__ == "__main__":
    problems = build_fig7() + build_fig8()
    if problems:
        print("\nLABEL COLLISIONS:")
        for p in problems:
            print("  " + p)
    else:
        print("\nlabel self-check: no label-label / label-edge overlaps")
