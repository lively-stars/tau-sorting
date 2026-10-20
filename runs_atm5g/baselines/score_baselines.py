#!/usr/bin/env python3
"""Score the published / hand-made opacity binnings on the paper's own objective.

Task A1: the A&A manuscript in ``overleaf-paper/main.tex`` optimizes a
$(\\tau,\\lambda)$ opacity-binning partition against the $Q_\\mathrm{rad}$ rms
residual, but carries no comparison against the binning that practitioners
actually use.  This script produces that comparison from the repo's own
scoring core (``qrad_core.score_binning``), so every number quoted in
``overleaf-paper/fragments/a1_baselines.tex`` is reproducible with one
command.

What is scored
--------------
1. The **classic 8-group** $\\tau$ binning (Ludwig 1992 / V\\"ogler et al. 2004),
   in the repo's default $\\tau$ edges, both $\\tau$-only and with the
   $\\lambda$ cut at 3.8 and the split flags ``00111100``.
2. The **C reference configurations** in ``global_tau.h`` and
   ``diff_binning/global_tau.h_*``: the 2-bin, 4-bin and 5-bin examples and
   the "12 bins, as in stagger" and "15 bins, as in stagger plus more"
   tables.  These are given in the C code's own convention
   (``Level_tau_*`` = log10 of the 5000-A continuum optical depth at the
   height where the sub-bin reaches $\\tau_\\lambda = 1$; ``Level_nu_*`` =
   ODF wavelength-bin indices), and are translated here into the repo's
   $(-\\log_{10}\\tau,\\,\\log_{10}\\lambda)$ plane -- see
   ``translate_c_config`` for the derivation and ``tau_reference_offset``
   for the measured size of the residual ambiguity.
3. The **optimized tables** of the paper (``trees/released/*.json``), scored
   with the same scorer so that published and optimized configurations can
   be compared band-for-band.

Objective (unchanged from the paper)
------------------------------------
rms of $(Q_\\mathrm{rad}^\\mathrm{bin} - Q_\\mathrm{rad}^\\mathrm{full})/\\rho$ over
$\\log_{10}\\tau_\\mathrm{Ross} \\in [-5, 3]$ against the full-ODF reference, with
``n_splits = 3``, ``smooth_window = 15`` and ``min_opacity_delta = 1.0``.

Usage
-----
    uv run python runs_atm5g/baselines/score_baselines.py

Writes ``baseline_bins.json`` (machine-readable) and ``baseline_bins.md``
(human-readable table + provenance) next to this file.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import qrad_core  # noqa: E402
import qrad_optimize  # noqa: E402
import tausort as ts  # noqa: E402
from kappa_band_reader import read_kappa_4_band_comparison  # noqa: E402

# --------------------------------------------------------------------------
# Fixed setup -- identical to the paper's defaults (qrad_core.WINDOW).
# --------------------------------------------------------------------------
WINDOW = (-5.0, 3.0)
SMOOTH_WINDOW = 15
N_SPLITS = 3
MIN_OPACITY_DELTA = 1.0

# The repo/paper search window in search coordinates: -log10(tau) and log10(lambda/A).
TAU_WINDOW = (-0.63, 7.0)
LAM_WINDOW = (3.0, 5.0)

MODELS = ("G2_1D.dat", "K4_p05.dat")

OUT_DIR = Path(__file__).resolve().parent

_EPS = 1e-9


# --------------------------------------------------------------------------
# Published / hand-made configurations
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ClassicConfig:
    """A hand-made binning given directly in the repo's search coordinates."""

    key: str
    label: str
    source: str
    tau_interior: tuple[float, ...]
    lam_interior: tuple[float, ...]
    flags: tuple[bool, ...]
    note: str = ""


@dataclass(frozen=True)
class CConfig:
    """A configuration given in the C code's `global_tau.h` convention.

    `tau_bot`/`tau_top` are log10 of the 5000-A continuum optical depth
    (tau5000) at the height where the sub-bin reaches tau_lambda = 1; -99 and
    +99 are the "no bound" sentinels of the C code.  `nu_bot`/`nu_top` are ODF
    wavelength-bin indices (bin `nu` spans edges `nu` and `nu+1`).
    """

    key: str
    label: str
    source: str
    tau_bot: tuple[float, ...]
    tau_top: tuple[float, ...]
    nu_bot: tuple[int, ...]
    nu_top: tuple[int, ...]
    note: str = ""


@dataclass(frozen=True)
class TreeConfig:
    """An optimized tree of the paper (a JSON file under trees/)."""

    key: str
    label: str
    source: str
    path: str
    model: str = "G2_1D.dat"
    note: str = ""


# --- the classic 8-group tau binning --------------------------------------
# Ludwig (1992) / Vogler et al. (2004) style tau groups, in the repo's
# -log10(tau) coordinate.  These are tausort.py's own default --tau-bin-edges
# ("refined without mid"), i.e. the eight-group ladder the C code's authors
# tuned for the solar photosphere.
CLASSIC_TAU_INTERIOR = (-0.4, -0.2375, -0.075, 0.15, 0.7, 1.5, 3.8)

CLASSIC_CONFIGS = (
    ClassicConfig(
        key="classic8_tau",
        label="classic 8-group tau (no lambda cut)",
        source="repo default --tau-bin-edges (Ludwig 1992 / Vogler et al. 2004 ladder)",
        tau_interior=CLASSIC_TAU_INTERIOR,
        lam_interior=(),
        flags=(False,) * 8,
        note="8 groups x 3 opacity segments = 24 bands",
    ),
    ClassicConfig(
        key="classic8_tau_lamsplit",
        label="classic 8-group tau + lambda cut at 3.8 (00111100)",
        source="repo kappa_36band_lm2_sl00111100_sp3_tau_..._lam_3_3.8_5.dat configuration",
        tau_interior=CLASSIC_TAU_INTERIOR,
        lam_interior=(3.8,),
        flags=(False, False, True, True, True, True, False, False),
        note="12 groups x 3 opacity segments = 36 bands",
    ),
)

# --- the C reference configurations ---------------------------------------
C_CONFIGS = (
    CConfig(
        key="c_2bin_m1p5",
        label="global_tau.h 2-bin (level -1.5)",
        source="diff_binning/global_tau.h_2bins (active Nbands=2)",
        tau_bot=(-1.5, -99.0),
        tau_top=(99.0, -1.5),
        nu_bot=(0, 0),
        nu_top=(328, 328),
        note="2 groups x 3 = 6 bands",
    ),
    CConfig(
        key="c_2bin_m4p5",
        label="global_tau.h 2-bin (level -4.5, the file's active config)",
        source="global_tau.h (active Nbands=2)",
        tau_bot=(-4.5, -99.0),
        tau_top=(99.0, -4.5),
        nu_bot=(0, 0),
        nu_top=(328, 328),
        note="2 groups x 3 = 6 bands",
    ),
    CConfig(
        key="c_4bin",
        label="global_tau.h 4-bin (-0.5, -1.5, -3.0)",
        source="global_tau.h (commented example) / diff_binning/global_tau.h_4bins (active)",
        tau_bot=(-0.5, -1.5, -3.0, -99.0),
        tau_top=(99.0, -0.5, -1.5, -3.0),
        nu_bot=(0, 0, 0, 0),
        nu_top=(328, 328, 328, 328),
        note="4 groups x 3 = 12 bands",
    ),
    CConfig(
        key="c_5bin",
        label="global_tau.h 5-bin (-0.25, -1.5, -3.0) with a lambda cut at bin 175",
        source="global_tau.h (commented Nbands=5 example)",
        tau_bot=(-0.25, -1.5, -3.0, -99.0, -99.0),
        tau_top=(99.0, -0.25, -1.5, -3.0, -3.0),
        nu_bot=(0, 0, 0, 0, 175),
        nu_top=(328, 328, 328, 175, 328),
        note="5 groups x 3 = 15 bands",
    ),
    CConfig(
        key="c_12bin_stagger",
        label="global_tau.h 12-bin 'as in stagger'",
        source="global_tau.h (commented) / diff_binning/global_tau.h_12bins (active)",
        tau_bot=(-1.46, -3.81, -99.00, -0.62, -0.62, -1.50, -2.28, -99.00, -0.62, -1.50, -2.28, -99.00),
        tau_top=(99.00, -1.46, -3.81, 99.00, 99.00, -0.62, -1.50, -2.28, 99.00, -0.62, -1.50, -2.28),
        nu_bot=(0, 0, 0, 159, 176, 159, 159, 159, 256, 183, 191, 244),
        nu_top=(159, 159, 159, 176, 256, 183, 191, 244, 328, 328, 328, 328),
        note="12 groups x 3 = 36 bands",
    ),
    CConfig(
        key="c_15bin_stagger_plus",
        label="diff_binning 15-bin 'as in stagger plus more'",
        source="diff_binning/global_tau.h_15bin (active Nbands=15)",
        tau_bot=(
            -1.46,
            -3.81,
            -6.00,
            -99.00,
            -0.62,
            -0.62,
            -1.50,
            -2.28,
            -4.00,
            -99.00,
            -0.62,
            -1.50,
            -2.28,
            -4.00,
            -99.00,
        ),
        tau_top=(
            99.00,
            -1.46,
            -3.81,
            -6.00,
            99.00,
            99.00,
            -0.62,
            -1.50,
            -2.28,
            -4.00,
            99.00,
            -0.62,
            -1.50,
            -2.28,
            -4.00,
        ),
        nu_bot=(0, 0, 0, 0, 159, 176, 159, 159, 159, 159, 256, 183, 191, 244, 244),
        nu_top=(159, 159, 159, 159, 176, 256, 183, 191, 244, 244, 328, 328, 328, 328, 328),
        note="15 groups x 3 = 45 bands",
    ),
)

# --- the optimized tables of the paper (for the band-budget match) --------
TREE_CONFIGS = (
    TreeConfig(
        key="opt_cap5_best",
        label="optimized, leaf cap 5 (paper best)",
        source="trees/released/trees__best_436.json",
        path="trees/released/trees__best_436.json",
    ),
    TreeConfig(
        key="opt_cap4",
        label="optimized, leaf cap 4",
        source="trees/released/trees__cap4_best.json",
        path="trees/released/trees__cap4_best.json",
    ),
    TreeConfig(
        key="opt_cap3",
        label="optimized, leaf cap 3",
        source="trees/released/trees__cap3_best.json",
        path="trees/released/trees__cap3_best.json",
    ),
    TreeConfig(
        key="opt_cap2",
        label="optimized, leaf cap 2",
        source="trees/released/trees__cap2_best.json",
        path="trees/released/trees__cap2_best.json",
    ),
    TreeConfig(
        key="opt_cap6",
        label="optimized, leaf cap 6",
        source="trees/released/trees__cap6_best.json",
        path="trees/released/trees__cap6_best.json",
    ),
    TreeConfig(
        key="opt_k4_cap5",
        label="optimized on K4, leaf cap 5 (K4 best)",
        source="trees/released/trees__k4_cap5_best.json",
        path="trees/released/trees__k4_cap5_best.json",
        model="K4_p05.dat",
    ),
    TreeConfig(
        key="opt_k4_cap6",
        label="optimized on K4, leaf cap 6 (K4 best overall)",
        source="trees/released/trees__k4_cap6_best.json",
        path="trees/released/trees__k4_cap6_best.json",
        model="K4_p05.dat",
    ),
)


# --- band-budget match: published vs optimized at the same band count ------
# (published config key, optimized config key or archived-table label).
# `None` marks a band budget for which the paper has no optimized table.
BAND_BUDGET_PAIRS = (
    ("c_2bin_m1p5@paper", "opt_cap2"),
    ("c_2bin_m4p5@paper", "opt_cap2"),
    ("c_4bin@paper", "opt_cap4"),
    ("c_5bin@paper", "opt_cap5_best"),
    ("classic8_tau@paper", "kappa_24band_tree8_sp3_9eaf9333.dat"),
    ("classic8_tau_lamsplit@paper", None),
    ("c_12bin_stagger@paper", None),
    ("c_15bin_stagger_plus@paper", None),
)


# --------------------------------------------------------------------------
# Translation: the C `global_tau.h` convention -> the repo's search plane
# --------------------------------------------------------------------------
#
# The C code (tausort.c, `sort()`) places a sub-bin (nu, bin) in band j when
#
#     Level_tau_bot[j] < log10(tau5000 at the height where tau_nu = 1)
#                      <= Level_tau_top[j]
#     and  Level_nu_bot[j] <= nu < Level_nu_top[j]
#
# with -99 / +99 meaning "no lower / no upper bound".  The C's optical depth
# is therefore log10(tau5000): the *continuum* optical depth at 5000 A,
# evaluated at the height where the sub-bin becomes optically thick.
#
# The repo's search plane (qrad_core.precompute -> tausort.assign_tree) uses
#     u = -log10(tau_Ross at the height where tau_lambda = 1)
#     x = log10(lambda / A)
# so the translation has two parts:
#
#   (a) the sign:  the C's L = log10(tau) maps to u = -L, and the C band
#       condition  L_bot < log10(tau) <= L_top  becomes
#       -L_top <= u < -L_bot.  The C's "no bound" sentinels map to the
#       ends of the search window: L_top = +99 (no upper bound on tau, i.e.
#       arbitrarily large tau, i.e. the top of the atmosphere) becomes the
#       lower edge of the tau window, and L_bot = -99 becomes the upper edge.
#
#   (b) the reference opacity: the C uses tau5000, the repo uses the
#       Rosseland mean tau.  `tau_reference_offset()` measures the size of
#       that difference on the atmosphere in use; it is small (median
#       0.09 dex), so the literal mapping u = -L is accurate to better than
#       a quarter of a dex -- far below the separation of the levels
#       themselves (0.62, 1.46, 1.50, 2.28, 3.81 ...).
#
# The wavelength axis needs no convention change: the C's `nu` index is the
# ODF wavelength-bin index (nu = 0 is the shortest wavelength, 90 A) and the
# repo's ODF wavelength grid is ordered the same way, so the C's bin
# boundaries are converted with the ODF edge grid.
#
# The C's rectangles are not always expressible in the repo's "columns" mode
# (a shared lambda split with one tau ladder per column): the 12- and 15-bin
# tables nest their lambda cuts differently in each tau slab, so they become
# general 2-D guillotine trees, which is the repo's native representation.
C_NO_BOUND = 99.0


def odf_lam_edges(model: str) -> np.ndarray:
    """log10(lambda/A) of the ODF's 329 wavelength edges (edge k bounds bin k)."""
    odf = qrad_core.inv_for(model)["odf"]
    return np.log10(np.asarray(odf.wavelength_grid) * 1e8)


def translate_c_config(cfg: CConfig, lam_lo: float, lam_hi: float, model: str) -> dict:
    """Translate a `global_tau.h` configuration into a repo guillotine tree.

    The C table is a list of (nu range, log10-tau range) rectangles; they tile
    the (nu, log10 tau) plane exactly (the C's band search walks the table
    from the last band down and takes the first match, which is the same
    partition).  The rectangles are mapped into the repo's (u, x) plane,
    clipped to the requested windows, and lifted into a guillotine tree.
    """
    lam_edges = odf_lam_edges(model)
    tau_lo, tau_hi = TAU_WINDOW
    rects: list[tuple[float, float, float, float]] = []
    for j in range(len(cfg.tau_bot)):
        l0 = float(lam_edges[cfg.nu_bot[j]])
        l1 = float(lam_edges[cfg.nu_top[j]])
        l0, l1 = max(l0, lam_lo), min(l1, lam_hi)
        if l1 - l0 <= _EPS:
            continue  # the C's cell lies entirely outside the lambda window
        bot = float(cfg.tau_bot[j])
        top = float(cfg.tau_top[j])
        u0 = tau_lo if top >= C_NO_BOUND else -top
        u1 = tau_hi if bot <= -C_NO_BOUND else -bot
        u0, u1 = max(u0, tau_lo), min(u1, tau_hi)
        if u1 - u0 <= _EPS:
            continue  # the C's cell lies entirely outside the tau window
        rects.append((u0, u1, l0, l1))
    _assert_exact_tiling(rects, (tau_lo, tau_hi, lam_lo, lam_hi))
    root = _rects_to_tree(rects, (tau_lo, tau_hi, lam_lo, lam_hi))
    _assert_tree_matches_rects(root, rects, (tau_lo, tau_hi, lam_lo, lam_hi))
    return {
        "window_tau": [float(tau_lo), float(tau_hi)],
        "window_lam": [float(lam_lo), float(lam_hi)],
        "root": root,
    }


def _assert_exact_tiling(rects, box) -> None:
    """The rectangles must tile `box` exactly: no gap, no overlap."""
    ulo, uhi, llo, lhi = box
    area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
    if abs(area - (uhi - ulo) * (lhi - llo)) > 1e-6:
        raise ValueError(f"rectangles do not tile the box: area {area} vs {(uhi - ulo) * (lhi - llo)}")
    for a in range(len(rects)):
        for b in range(a + 1, len(rects)):
            ra, rb = rects[a], rects[b]
            du = min(ra[1], rb[1]) - max(ra[0], rb[0])
            dl = min(ra[3], rb[3]) - max(ra[2], rb[2])
            if du > _EPS and dl > _EPS:
                raise ValueError(f"rectangles {a} and {b} overlap")


def _rects_to_tree(rects, box):
    """Lift an exact rectangle tiling into a guillotine tree (lo-before-hi DFS)."""
    ulo, uhi, llo, lhi = box
    if len(rects) == 1:
        r = rects[0]
        if max(abs(r[0] - ulo), abs(r[1] - uhi), abs(r[2] - llo), abs(r[3] - lhi)) > 1e-6:
            raise ValueError("single rectangle does not fill its box")
        return {"leaf": True}
    for u in sorted({r[0] for r in rects} | {r[1] for r in rects}):
        if not (ulo + _EPS < u < uhi - _EPS):
            continue
        lo = [r for r in rects if r[1] <= u + _EPS]
        hi = [r for r in rects if r[0] >= u - _EPS]
        if lo and hi and len(lo) + len(hi) == len(rects):
            return {
                "axis": "tau",
                "at": float(u),
                "lo": _rects_to_tree(lo, (ulo, u, llo, lhi)),
                "hi": _rects_to_tree(hi, (u, uhi, llo, lhi)),
            }
    for l in sorted({r[2] for r in rects} | {r[3] for r in rects}):
        if not (llo + _EPS < l < lhi - _EPS):
            continue
        lo = [r for r in rects if r[3] <= l + _EPS]
        hi = [r for r in rects if r[2] >= l - _EPS]
        if lo and hi and len(lo) + len(hi) == len(rects):
            return {
                "axis": "lam",
                "at": float(l),
                "lo": _rects_to_tree(lo, (ulo, uhi, llo, l)),
                "hi": _rects_to_tree(hi, (ulo, uhi, l, lhi)),
            }
    raise ValueError("rectangle set is not guillotine")


def _assert_tree_matches_rects(root, rects, box) -> None:
    leaves = list(ts._iter_leaf_rects(root, box))
    if len(leaves) != len(rects):
        raise ValueError(f"tree has {len(leaves)} leaves, expected {len(rects)}")

    def key(r):
        return (round(r[0], 9), round(r[1], 9), round(r[2], 9), round(r[3], 9))

    if sorted(map(key, leaves)) != sorted(map(key, rects)):
        raise ValueError("tree leaves differ from the translated rectangles")


def tau_reference_offset(model: str) -> dict:
    """Measure the size of the C-vs-repo tau-reference difference.

    The C sorts on log10(tau5000) at the height where the sub-bin reaches
    tau_lambda = 1; the repo sorts on -log10(tau_Ross) at the same height.
    This computes both coordinates for every sub-bin of `model` and reports
    their difference, which bounds the error of the literal u = -L mapping.
    """
    from scipy.integrate import cumulative_trapezoid
    from scipy.interpolate import RegularGridInterpolator

    inv = qrad_core.inv_for(model)
    atm, odf, cont = inv["atm"], inv["odf"], inv["cont"]
    lam_edges = odf_lam_edges(model)
    centers = 0.5 * (lam_edges[:-1] + lam_edges[1:])
    i5000 = int(np.argmin(np.abs(centers - np.log10(5000.0))))

    # continuum absorption at 5000 A, interpolated onto the atmosphere
    interp = RegularGridInterpolator(
        (np.asarray(odf.T), np.asarray(odf.P)),
        np.asarray(cont.kappa_abs)[:, :, i5000],
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    k_atm = interp(np.column_stack((np.log10(np.asarray(atm.T)), np.log10(np.asarray(atm.p)))))
    heights = np.asarray(atm.z)[::-1]
    tau5000 = cumulative_trapezoid(k_atm * np.asarray(atm.rho), heights, initial=0)[1:]

    h_idx, _ = ts.get_depth_at_tau_values_from_full_opacity(
        atm, inv["interpolated_opacity"], inv["wl_centers"], tau_values=[0.1, 1.0]
    )
    h = np.clip(np.asarray(h_idx[:, -1], dtype=int), 0, len(tau5000) - 1)
    y_repo = -np.log10(np.clip(np.asarray(inv["tau_ross"])[h], 1e-300, None))
    y_c = -np.log10(np.clip(tau5000[h], 1e-300, None))
    d = y_repo - y_c
    return {
        "model": model,
        "offset_dex_median": float(np.median(d)),
        "offset_dex_mean": float(np.mean(d)),
        "offset_dex_p10": float(np.percentile(d, 10)),
        "offset_dex_p90": float(np.percentile(d, 90)),
        "offset_dex_absmax": float(np.abs(d).max()),
        "n_subbins": int(d.size),
    }


def c_level_mismatch(cfg: CConfig, model: str) -> dict:
    """How many sub-bins change tau group when the C's own tau coordinate is used.

    For every finite level L of the C table, the bands that carry L as their
    lower edge define a wavelength region; inside that region the C puts a
    sub-bin "above" L when log10(tau5000) > L, and the translated tree puts
    it "above" when -log10(tau_Ross) > -L.  The mismatch count is the number
    of sub-bins for which the two disagree.
    """
    inv = qrad_core.inv_for(model)
    atm, odf, cont = inv["atm"], inv["odf"], inv["cont"]
    lam_edges = odf_lam_edges(model)
    centers = 0.5 * (lam_edges[:-1] + lam_edges[1:])
    i5000 = int(np.argmin(np.abs(centers - np.log10(5000.0))))
    from scipy.integrate import cumulative_trapezoid
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator(
        (np.asarray(odf.T), np.asarray(odf.P)),
        np.asarray(cont.kappa_abs)[:, :, i5000],
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    k_atm = interp(np.column_stack((np.log10(np.asarray(atm.T)), np.log10(np.asarray(atm.p)))))
    heights = np.asarray(atm.z)[::-1]
    tau5000 = cumulative_trapezoid(k_atm * np.asarray(atm.rho), heights, initial=0)[1:]
    h_idx, _ = ts.get_depth_at_tau_values_from_full_opacity(
        atm, inv["interpolated_opacity"], inv["wl_centers"], tau_values=[0.1, 1.0]
    )
    h = np.clip(np.asarray(h_idx[:, -1], dtype=int), 0, len(tau5000) - 1)
    y_repo = -np.log10(np.clip(np.asarray(inv["tau_ross"])[h], 1e-300, None))
    y_c = -np.log10(np.clip(tau5000[h], 1e-300, None))

    # per-sub-bin ODF bin index (the C's nu)
    odf_bin = ts.band_average_precompute(odf)["bin_of_subbin"]
    odf_bin = np.asarray(odf_bin)

    total = 0
    mismatch = 0
    per_level = {}
    for level in sorted({b for b in cfg.tau_bot if b > -C_NO_BOUND}):
        # the wavelength region over which this level is a boundary
        cells = [(cfg.nu_bot[j], cfg.nu_top[j]) for j in range(len(cfg.tau_bot)) if cfg.tau_bot[j] == level]
        lo_nu = min(c[0] for c in cells)
        hi_nu = max(c[1] for c in cells)
        sel = (odf_bin >= lo_nu) & (odf_bin < hi_nu)
        if not np.any(sel):
            continue
        above_c = y_c[sel] < -level
        above_r = y_repo[sel] < -level
        n_mis = int(np.count_nonzero(above_c != above_r))
        per_level[f"{level:+.2f}"] = {
            "n_subbins": int(np.count_nonzero(sel)),
            "n_mismatch": n_mis,
            "mismatch_fraction": n_mis / max(1, int(np.count_nonzero(sel))),
        }
        total += int(np.count_nonzero(sel))
        mismatch += n_mis
    return {
        "model": model,
        "n_subbins_in_levels": total,
        "n_mismatch": mismatch,
        "mismatch_fraction": mismatch / max(1, total),
        "per_level": per_level,
    }


# --------------------------------------------------------------------------
# Building the trees of the hand-made configurations
# --------------------------------------------------------------------------
def classic_tree(cfg: ClassicConfig, lam_lo: float, lam_hi: float) -> dict:
    """A classic (shared-tau + per-group lambda split) binning as a guillotine tree."""
    tau_edges = [TAU_WINDOW[0], *cfg.tau_interior, TAU_WINDOW[1]]
    lam_cells = [lam_lo, *cfg.lam_interior, lam_hi]
    lpt = [list(lam_cells) if bool(f) else [lam_lo, lam_hi] for f in cfg.flags]
    return qrad_optimize.tree_from_lpt(tau_edges, lpt)


def score_tree(tree: dict, model: str) -> dict:
    """Score a guillotine tree with the paper's objective."""
    res = qrad_core.score_binning(
        None,
        None,
        None,
        model,
        binning_tree=tree,
        window=WINDOW,
        smooth_window=SMOOTH_WINDOW,
        n_splits=N_SPLITS,
        min_opacity_delta=MIN_OPACITY_DELTA,
    )
    return res


def score_kappa_dat(path: Path, model: str) -> dict:
    """Score an archived C-format kappa table (kap_mean = ln(mixed)) on `model`."""
    inv = qrad_core.inv_for(model)
    g = read_kappa_4_band_comparison(str(path))
    q, _k, _qpb = qrad_core._qrad_from_table(
        inv,
        np.asarray(g.kap_mean, dtype=np.float64),
        np.asarray(g.B_band, dtype=np.float64),
        np.asarray(g.tab_T, dtype=np.float64),
        np.asarray(g.tab_p, dtype=np.float64),
    )
    ref = qrad_core.reference(model)
    resid = (q - ref["q_full"]) / ref["rho"]
    in_win = (ref["ltau"] >= min(WINDOW)) & (ref["ltau"] <= max(WINDOW))
    rms = float(np.sqrt(np.mean((resid[in_win]) ** 2)))
    return {
        "rms": rms,
        "max_abs": float(np.abs(resid[in_win]).max()),
        "n_bands": int(g.Nbands_out),
        "path": str(path),
    }


# --------------------------------------------------------------------------
# Cross-checks
# --------------------------------------------------------------------------
def crosscheck_archived_dat(model: str) -> dict:
    """Confirm the in-memory classic configurations ARE the archived .dat tables.

    Rebuilds the two classic 8-group binnings, writes them with
    `qrad_core.save_kappa_dat` and compares the C-format tables with the
    archived `kappa_*band_*.dat` files in the repo root: band count,
    empty-band mask, and the band-mean opacity tables (kap_mean = ln(mixed))
    band for band.

    The archived tables were written in June 2026, before `smooth_window`
    became 15, so the comparison is scanned over the smoothing widths; the
    archived tables are reproduced by the width in force at the time.
    """
    import tempfile

    cases = (
        (
            "classic8_tau_lamsplit",
            "kappa_36band_lm2_sl00111100_sp3_tau_-0.6347_-0.4_-0.2375_-0.075_0.15_0.7_1.5_3.8_7_lam_3_3.8_5.dat",
            CLASSIC_CONFIGS[1],
            (3.0, 5.0),
        ),
        (
            "classic8_tau",
            "kappa_24band_tg8_sp3_tau_-0.6347_-0.4_-0.2375_-0.075_0.15_0.7_1.5_3.8_7_lam_3_5.dat",
            CLASSIC_CONFIGS[0],
            (3.0, 5.0),
        ),
    )
    out: dict = {}
    for key, filename, cfg, lam_window in cases:
        archived = _REPO / filename
        entry: dict = {"archived": filename, "archived_exists": archived.exists()}
        if not archived.exists():
            out[key] = entry
            continue
        b = read_kappa_4_band_comparison(str(archived))
        kb = np.asarray(b.kap_mean, dtype=np.float64)
        bb = np.asarray(b.B_band, dtype=np.float64)
        tree = classic_tree(cfg, *lam_window)
        scored = score_tree(tree, model)
        entry["members_per_band"] = [int(v) for v in np.asarray(scored["members"])]
        entry["n_groups"] = scored["n_groups"]
        entry["n_bands"] = scored["n_bands"]
        entry["rms"] = scored["rms"]
        scan = []
        for smooth in (5, 7, 15, 21):
            with tempfile.TemporaryDirectory() as tmp:
                fresh = Path(tmp) / "fresh.dat"
                qrad_core.save_kappa_dat(
                    None,
                    None,
                    None,
                    model,
                    binning_tree=tree,
                    path=str(fresh),
                    n_splits=N_SPLITS,
                    smooth_window=smooth,
                    min_opacity_delta=MIN_OPACITY_DELTA,
                )
                a = read_kappa_4_band_comparison(str(fresh))
            ka = np.asarray(a.kap_mean, dtype=np.float64)
            ba = np.asarray(a.B_band, dtype=np.float64)
            finite = np.isfinite(ka) & np.isfinite(kb)
            d = float(np.max(np.abs(ka[finite] - kb[finite]))) if finite.any() else float("inf")
            scan.append(
                {
                    "smooth_window": smooth,
                    "kap_mean_max_abs_diff": d,
                    "B_band_max_abs_diff": float(np.max(np.abs(ba - bb))),
                    "empty_band_mask_equal": bool(
                        np.array_equal(np.isnan(ka).all(axis=(1, 2)), np.isnan(kb).all(axis=(1, 2)))
                    ),
                    "n_bands_fresh": int(a.Nbands_out),
                    "n_bands_archived": int(b.Nbands_out),
                }
            )
        entry["scan"] = scan
        best = min(scan, key=lambda s: s["kap_mean_max_abs_diff"])
        entry["best"] = best
        entry["reproduced"] = bool(best["kap_mean_max_abs_diff"] < 1e-4 and best["empty_band_mask_equal"])
        out[key] = entry
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def _fmt(x: float | None, spec: str = ".4e") -> str:
    if x is None:
        return "n/a"
    return format(x, spec)


def run() -> dict:
    results: dict = {
        "setup": {
            "objective": "rms of (Q_rad^bin - Q_rad^full)/rho over log10(tau_Ross) in [-5, 3]",
            "window": list(WINDOW),
            "smooth_window": SMOOTH_WINDOW,
            "n_splits": N_SPLITS,
            "min_opacity_delta": MIN_OPACITY_DELTA,
            "tau_window_search_coords": list(TAU_WINDOW),
            "lambda_window_search_coords": list(LAM_WINDOW),
            "models": list(MODELS),
            "scorer": "qrad_core.score_binning (tree mode) / qrad_core._qrad_from_table (archived .dat)",
        },
        "published": [],
        "optimized": [],
        "archived_tables": [],
        "crosschecks": {},
    }

    # --- warm the per-model caches and measure the tau-reference offset ----
    for model in MODELS:
        qrad_core.inv_for(model)
        results["crosschecks"].setdefault("tau_reference_offset", {})[model] = tau_reference_offset(model)

    # --- published / hand-made configurations --------------------------------
    for cfg in CLASSIC_CONFIGS:
        for lam_lo, lam_hi, lam_tag in (
            (LAM_WINDOW[0], LAM_WINDOW[1], "paper"),
            (None, None, "full_spectrum"),
        ):
            if lam_tag == "full_spectrum":
                edges = odf_lam_edges(MODELS[0])
                lam_lo, lam_hi = float(edges[0]), float(edges[-1])
            tree = classic_tree(cfg, lam_lo, lam_hi)
            entry = {
                "key": f"{cfg.key}@{lam_tag}",
                "label": cfg.label,
                "source": cfg.source,
                "note": cfg.note,
                "lambda_window": [lam_lo, lam_hi],
                "lambda_window_tag": lam_tag,
                "tree": tree,
                "scores": {},
            }
            for model in MODELS:
                res = score_tree(tree, model)
                entry["scores"][model] = {
                    "rms": res["rms"],
                    "max_abs": res["max_abs"],
                    "int_q_pct": res["int_q_pct"],
                    "n_groups": res["n_groups"],
                    "n_bands": res["n_bands"],
                    "n_empty": res["n_empty"],
                    "assigned": res["assigned"],
                    "total_subbins": res["total_subbins"],
                }
            results["published"].append(entry)

    for cfg in C_CONFIGS:
        for lam_lo, lam_hi, lam_tag in (
            (LAM_WINDOW[0], LAM_WINDOW[1], "paper"),
            (None, None, "full_spectrum"),
        ):
            if lam_tag == "full_spectrum":
                edges = odf_lam_edges(MODELS[0])
                lam_lo, lam_hi = float(edges[0]), float(edges[-1])
            tree = translate_c_config(cfg, lam_lo, lam_hi, MODELS[0])
            entry = {
                "key": f"{cfg.key}@{lam_tag}",
                "label": cfg.label,
                "source": cfg.source,
                "note": cfg.note,
                "lambda_window": [lam_lo, lam_hi],
                "lambda_window_tag": lam_tag,
                "tree": tree,
                "scores": {},
            }
            for model in MODELS:
                res = score_tree(tree, model)
                entry["scores"][model] = {
                    "rms": res["rms"],
                    "max_abs": res["max_abs"],
                    "int_q_pct": res["int_q_pct"],
                    "n_groups": res["n_groups"],
                    "n_bands": res["n_bands"],
                    "n_empty": res["n_empty"],
                    "assigned": res["assigned"],
                    "total_subbins": res["total_subbins"],
                }
            results["published"].append(entry)

    # --- the optimized tables of the paper ----------------------------------
    for cfg in TREE_CONFIGS:
        path = _REPO / cfg.path
        entry = {
            "key": cfg.key,
            "label": cfg.label,
            "source": cfg.source,
            "note": cfg.note,
            "native_model": cfg.model,
            "scores": {},
        }
        if not path.exists():
            entry["missing"] = True
            results["optimized"].append(entry)
            continue
        tree = json.loads(path.read_text())
        entry["tree"] = tree
        for model in MODELS:
            res = score_tree(tree, model)
            entry["scores"][model] = {
                "rms": res["rms"],
                "max_abs": res["max_abs"],
                "int_q_pct": res["int_q_pct"],
                "n_groups": res["n_groups"],
                "n_bands": res["n_bands"],
                "n_empty": res["n_empty"],
            }
        results["optimized"].append(entry)

    # --- archived C-format tables (the paper's cap-8 control + grey) --------
    archived = sorted(_REPO.glob("kappa_24band_tree8_sp3_*.dat"))
    for path in archived:
        results["archived_tables"].append({"label": path.name, "scores": {m: score_kappa_dat(path, m) for m in MODELS}})
    grey = _REPO / "data" / "kappa_grey.dat"
    if grey.exists():
        results["archived_tables"].append(
            {"label": "data/kappa_grey.dat (grey baseline)", "scores": {m: score_kappa_dat(grey, m) for m in MODELS}}
        )

    # --- cross-checks --------------------------------------------------------
    results["crosschecks"]["classic_vs_archived_dat"] = crosscheck_archived_dat(MODELS[0])
    for cfg in C_CONFIGS:
        results["crosschecks"].setdefault("c_level_mismatch", {})[cfg.key] = {
            m: c_level_mismatch(cfg, m) for m in MODELS
        }
    results["band_budget"] = {m: band_budget_match(results, m) for m in MODELS}
    return results


def band_budget_match(results: dict, model: str) -> list[dict]:
    """Published configurations against the optimized table of the same band count."""
    pub = {e["key"]: e for e in results["published"]}
    opt = {e["key"]: e for e in results["optimized"]}
    arch = {e["label"]: e for e in results["archived_tables"]}
    rows = []
    for pub_key, opt_key in BAND_BUDGET_PAIRS:
        p = pub.get(pub_key)
        if p is None:
            continue
        ps = p["scores"][model]
        row = {
            "published_key": pub_key,
            "published_label": p["label"],
            "n_bands": ps["n_bands"],
            "n_groups": ps["n_groups"],
            "published_rms": ps["rms"],
            "optimized_key": opt_key,
            "optimized_label": None,
            "optimized_rms": None,
        }
        if opt_key is not None and opt_key in opt and "scores" in opt[opt_key]:
            o = opt[opt_key]["scores"][model]
            row["optimized_label"] = opt[opt_key]["label"]
            row["optimized_rms"] = o["rms"]
            row["optimized_n_groups"] = o["n_groups"]
        elif opt_key is not None and opt_key in arch:
            o = arch[opt_key]["scores"][model]
            row["optimized_label"] = f"optimized, leaf cap 8 (archived {opt_key})"
            row["optimized_rms"] = o["rms"]
            row["optimized_n_groups"] = o["n_bands"] // N_SPLITS
        if row["optimized_rms"]:
            row["ratio_published_over_optimized"] = row["published_rms"] / row["optimized_rms"]
        rows.append(row)
    return rows


def _row(label: str, entry: dict, model: str) -> str:
    s = entry.get("scores", {}).get(model)
    if s is None:
        return f"| {label} | n/a | n/a | n/a | n/a |"
    return f"| {label} | {s['n_groups']} | {s['n_bands']} | {_fmt(s['rms'])} | {_fmt(s['int_q_pct'], '.3f')} |"


def write_markdown(results: dict, path: Path) -> None:
    lines: list[str] = []
    a = lines.append
    a("# Published vs optimized opacity binnings (task A1)")
    a("")
    a("Objective (the paper's own): rms of `(Q_rad^bin - Q_rad^full)/rho` over")
    a(f"`log10(tau_Ross)` in `[{WINDOW[0]}, {WINDOW[1]}]` against the full-ODF reference,")
    a(f"`n_splits={N_SPLITS}`, `smooth_window={SMOOTH_WINDOW}`, `min_opacity_delta={MIN_OPACITY_DELTA}`.")
    a(
        f"Search window: `-log10(tau) in [{TAU_WINDOW[0]}, {TAU_WINDOW[1]}]`, `log10(lambda/A) in "
        f"[{LAM_WINDOW[0]}, {LAM_WINDOW[1]}]`."
    )
    a("")
    a("Generated by `runs_atm5g/baselines/score_baselines.py` (deterministic, re-runnable).")
    a("")

    a("## Published / hand-made configurations")
    a("")
    a("`@paper` = the paper's lambda window [3, 5]; `@full_spectrum` = the configuration's own")
    a("lambda range (the whole ODF, log10 lambda in [1.953, 5.0]).")
    a("")
    for model in MODELS:
        a(f"### {model}")
        a("")
        a("| configuration | groups | bands | rms | int Q (%) |")
        a("| --- | --- | --- | --- | --- |")
        for entry in results["published"]:
            a(_row(f"{entry['label']} `{entry['key'].split('@')[1]}`", entry, model))
        a("")

    a("## Optimized tables of the paper (same scorer)")
    a("")
    for model in MODELS:
        a(f"### {model}")
        a("")
        a("| configuration | groups | bands | rms | int Q (%) |")
        a("| --- | --- | --- | --- | --- |")
        for entry in results["optimized"]:
            a(_row(entry["label"], entry, model))
        a("")

    a("## Archived C-format tables (scored from disk)")
    a("")
    a("| table | bands | rms G2 | rms K4 |")
    a("| --- | --- | --- | --- |")
    for entry in results["archived_tables"]:
        g2 = entry["scores"].get("G2_1D.dat")
        k4 = entry["scores"].get("K4_p05.dat")
        nb = g2["n_bands"] if g2 else "n/a"
        a(f"| {entry['label']} | {nb} | {_fmt(g2['rms']) if g2 else 'n/a'} | {_fmt(k4['rms']) if k4 else 'n/a'} |")
    a("")

    a("## Band-budget-matched comparison")
    a("")
    a("Each published configuration against the optimized table with the **same number of bands**")
    a("(3 opacity segments per group, `n_splits = 3`).")
    a("")
    for model in MODELS:
        a(f"### {model}")
        a("")
        a("| bands | published configuration | rms | optimized configuration | rms | ratio |")
        a("| --- | --- | --- | --- | --- | --- |")
        for row in results["band_budget"][model]:
            ratio = row.get("ratio_published_over_optimized")
            a(
                f"| {row['n_bands']} | {row['published_label']} | {_fmt(row['published_rms'])} | "
                f"{row['optimized_label'] or 'not available'} | "
                f"{_fmt(row['optimized_rms']) if row['optimized_rms'] else 'n/a'} | "
                f"{f'{ratio:.1f}' if ratio else 'n/a'} |"
            )
        a("")

    a("## Provenance and cross-checks")
    a("")
    cc = results["crosschecks"]
    a("### tau-reference offset (C `log10(tau5000)` vs repo `-log10(tau_Ross)`)")
    a("")
    a("| model | median (dex) | mean | p10 | p90 | max abs |")
    a("| --- | --- | --- | --- | --- | --- |")
    for model, d in cc["tau_reference_offset"].items():
        a(
            f"| {model} | {d['offset_dex_median']:+.3f} | {d['offset_dex_mean']:+.3f} | "
            f"{d['offset_dex_p10']:+.3f} | {d['offset_dex_p90']:+.3f} | {d['offset_dex_absmax']:.3f} |"
        )
    a("")
    a("### sub-bins that change tau group under the literal level translation")
    a("")
    a("For every finite level of a C table, the sub-bins of its wavelength region are tested")
    a("against the C's own coordinate (`log10 tau5000`) and against the translated one")
    a("(`-log10 tau_Ross`); the row counts the tests that disagree.")
    a("")
    a("| config | model | sub-bin x level tests | disagreeing | fraction |")
    a("| --- | --- | --- | --- | --- |")
    for key, per_model in cc["c_level_mismatch"].items():
        for model, d in per_model.items():
            a(
                f"| {key} | {model} | {d['n_subbins_in_levels']} | {d['n_mismatch']} | "
                f"{d['mismatch_fraction'] * 100:.2f}% |"
            )
    a("")
    a("### in-memory classic configurations vs the archived .dat tables")
    a("")
    for key, v in cc["classic_vs_archived_dat"].items():
        a(f"**{key}** — archived `{v.get('archived')}` (exists: {v.get('archived_exists')})")
        a("")
        if "scan" not in v:
            continue
        a("| smooth_window | max abs diff in kap_mean | max abs diff in B_band | empty-band mask equal |")
        a("| --- | --- | --- | --- |")
        for s in v["scan"]:
            a(
                f"| {s['smooth_window']} | {s['kap_mean_max_abs_diff']:.3g} | {s['B_band_max_abs_diff']:.3g} | "
                f"{s['empty_band_mask_equal']} |"
            )
        a("")
        a(
            f"Reproduced: **{v['reproduced']}** (at smooth_window {v['best']['smooth_window']}, "
            f"{v['best']['n_bands_fresh']} bands vs {v['best']['n_bands_archived']} archived)."
        )
        a("")
        a(f"Groups {v['n_groups']}, bands {v['n_bands']}, members per band: {v['members_per_band']}.")
        a("")
    a("")
    a("### sources of the published configurations")
    a("")
    for entry in results["published"]:
        if entry["lambda_window_tag"] != "paper":
            continue
        a(f"- **{entry['label']}** — {entry['source']}  \n  {entry['note']}")
    a("")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    results = run()
    (OUT_DIR / "baseline_bins.json").write_text(json.dumps(results, indent=1, sort_keys=False) + "\n")
    write_markdown(results, OUT_DIR / "baseline_bins.md")

    print("\n=== published / hand-made configurations (paper lambda window [3, 5]) ===")
    hdr = f"{'configuration':52s} {'grp':>3s} {'bnd':>4s} {'rms G2':>12s} {'rms K4':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for entry in results["published"]:
        if entry["lambda_window_tag"] != "paper":
            continue
        g2 = entry["scores"].get("G2_1D.dat")
        k4 = entry["scores"].get("K4_p05.dat")
        print(f"{entry['label'][:52]:52s} {g2['n_groups']:3d} {g2['n_bands']:4d} {g2['rms']:12.4e} {k4['rms']:12.4e}")
    print("\n=== optimized tables of the paper ===")
    print(hdr)
    print("-" * len(hdr))
    for entry in results["optimized"]:
        g2 = entry.get("scores", {}).get("G2_1D.dat")
        k4 = entry.get("scores", {}).get("K4_p05.dat")
        if g2 is None:
            print(f"{entry['label'][:52]:52s}   MISSING")
            continue
        print(f"{entry['label'][:52]:52s} {g2['n_groups']:3d} {g2['n_bands']:4d} {g2['rms']:12.4e} {k4['rms']:12.4e}")
    print("\n=== band-budget-matched comparison (G2) ===")
    print(f"{'bands':>5s}  {'published':46s} {'rms':>11s}  {'optimized':40s} {'rms':>11s}  ratio")
    for row in results["band_budget"]["G2_1D.dat"]:
        ratio = row.get("ratio_published_over_optimized")
        print(
            f"{row['n_bands']:5d}  {row['published_label'][:46]:46s} {row['published_rms']:11.4e}  "
            f"{(row['optimized_label'] or 'not available')[:40]:40s} "
            f"{(row['optimized_rms'] or float('nan')):11.4e}  {f'{ratio:.1f}' if ratio else 'n/a'}"
        )

    print("\n=== archived C-format tables ===")
    for entry in results["archived_tables"]:
        g2 = entry["scores"].get("G2_1D.dat")
        k4 = entry["scores"].get("K4_p05.dat")
        print(f"{entry['label'][:60]:60s} {g2['n_bands']:4d} {g2['rms']:12.4e} {k4['rms']:12.4e}")
    print(f"\nwrote {OUT_DIR / 'baseline_bins.json'}")
    print(f"wrote {OUT_DIR / 'baseline_bins.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
