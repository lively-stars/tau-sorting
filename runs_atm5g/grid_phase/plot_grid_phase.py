#!/usr/bin/env python3
"""Why group 9 looks special: Q_rad rms depends on where the 10 km grid points fall on the
sharp cooling front near tau_Ross ~ 1.

Resamples groups 08/09/10 onto the same 10 km grid shifted by a fraction of a step, scores a
fixed binning (G2 winner, trees/best_436.json) on each, and plots
  (a) top: full-ODF cooling rate Q_full/rho (2 km resampling = the continuous curve);
      bottom: residual (Q_bin - Q_full)/rho on the shipped 10 km grids,
  (b) group 9 only, top: where the shipped (unlucky) and shifted 10 km grids sample the
      cooling front, binned Q on the shipped grid; bottom: residual at those shifts,
  (c) rms vs grid shift for the three groups.
Run from the repo root:  uv run python runs_atm5g/grid_phase/plot_grid_phase.py
"""

import json
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import qrad_core as qc  # noqa: E402

TREE = json.load(open(REPO / "trees/best_436.json"))
GROUPS = {"08": "#257de0", "09": "#f47230", "10": "#00b894"}
SHIFTS = np.arange(0.0, 1.0001, 0.125)
OUT = pathlib.Path(__file__).with_name("grid_phase.png")


def shifted_model(g, frac, outdir, dz=None):
    """Resample onto the 10 km grid shifted by frac of a step, or onto a uniform dz grid."""
    a = np.loadtxt(REPO / f"models/mean_atmosphere_group_{g}.dat")[::-1]  # z ascending
    z = a[:, 0]
    if dz is None:
        zn = (z - frac * qc.DZ)[1:]  # same spacing, shifted, inside the original range
    else:
        zn = np.arange(z[0], z[-1] + 1.0, dz)
    b = np.column_stack(
        [
            zn,
            np.exp(np.interp(zn, z, np.log(a[:, 1]))),
            np.exp(np.interp(zn, z, np.log(a[:, 2]))),
            np.interp(zn, z, a[:, 3]),
        ]
    )[::-1]
    name = f"g{g}_sh{int(round(frac * 1000)):04d}.dat" if dz is None else f"g{g}_dz{int(dz)}.dat"
    np.savetxt(outdir / name, b)
    return name


with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    qc.MODELS_DIR = td
    scores, prof, fine = {}, {}, {}
    for g in GROUPS:
        scores[g] = []
        for s in SHIFTS:
            name = shifted_model(g, s, td)
            r = qc.score_binning(None, None, None, name, binning_tree=TREE)
            ref = qc.reference(name)
            scores[g].append(r["rms"])
            prof[(g, s)] = dict(lt=ref["ltau"], rho=ref["rho"], qf=ref["q_full"], q=np.asarray(r["q"]), res=r["resid"])
            print(f"g{g} shift {s:.3f}: rms {r['rms']:.3e}", flush=True)
            qc._INV_CACHE.pop(name, None)  # ~GBs per model; 27 models otherwise exhaust memory
            qc._REF_CACHE.pop(name, None)
        # 2 km resampling: the cooling-rate curve between the 10 km points
        name = shifted_model(g, 0.0, td, dz=2.0e5)
        ref = qc.reference(name)
        fine[g] = dict(lt=np.asarray(ref["ltau"]), qr=np.asarray(ref["q_full"]) / np.asarray(ref["rho"]))
        qc._INV_CACHE.pop(name, None)
        qc._REF_CACHE.pop(name, None)

fig = plt.figure(figsize=(18, 9), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
axa_t = fig.add_subplot(gs[0, 0])
axa_b = fig.add_subplot(gs[1, 0], sharex=axa_t)
axb_t = fig.add_subplot(gs[0, 1])
axb_b = fig.add_subplot(gs[1, 1], sharex=axb_t)
axc = fig.add_subplot(gs[:, 2])
XL = (-1.0, 1.5)
FRONT = (-0.15, 0.5)  # where group 9's shipped-grid residual concentrates

# (a) top: cooling rates; bottom: residual on shipped grids
for g, c in GROUPS.items():
    f = fine[g]
    axa_t.plot(f["lt"], f["qr"] / 1e10, color=c, lw=2, label=f"group {g}")
    p = prof[(g, 0.0)]
    axa_b.plot(p["lt"], p["res"] / 1e8, "-o", color=c, ms=4, lw=1.5, label=f"group {g}")
axa_t.set_ylabel("Q_full/ρ  [1e10]   (<0 = cooling)")
axa_t.set_title(
    "(a) Cooling rate (top) and binning residual (bottom)\nshipped 10 km grids, same G2 binning on all three",
    loc="left",
)
axa_t.legend(frameon=False)
axa_b.set_ylabel("(Q_bin − Q_full)/ρ  [1e8]")

# (b) group 9: where each 10 km grid samples the front
f = fine["09"]
axb_t.plot(f["lt"], f["qr"] / 1e10, color="#bbbbbb", lw=3, label="full ODF, 2 km (continuous)", zorder=1)
k0, k5 = list(SHIFTS).index(0.0), list(SHIFTS).index(0.5)
p0, p5 = prof[("09", 0.0)], prof[("09", 0.5)]
axb_t.plot(
    p0["lt"],
    p0["qf"] / p0["rho"] / 1e10,
    "o",
    color="#f47230",
    ms=8,
    mec="white",
    mew=1.5,
    label="shipped 10 km grid (unlucky)",
    zorder=3,
)
axb_t.plot(
    p0["lt"],
    p0["q"] / p0["rho"] / 1e10,
    "s",
    mfc="none",
    mec="#f47230",
    ms=8,
    mew=1.5,
    label=f"binned on shipped grid (rms {scores['09'][k0] / 1e7:.0f}e7)",
    zorder=3,
)
axb_t.plot(
    p5["lt"],
    p5["qf"] / p5["rho"] / 1e10,
    "o",
    color="#191919",
    ms=6,
    mec="white",
    mew=1,
    label=f"grid shifted ½ step (rms {scores['09'][k5] / 1e7:.0f}e7)",
    zorder=2,
)
axb_t.set_ylabel("Q_rad/ρ  [1e10]")
axb_t.set_title(
    "(b) Group 9: where 10 km points land on the front\n(top) and residual per grid placement (bottom)", loc="left"
)
axb_t.legend(frameon=False, fontsize=9, loc="lower left")
for sh, c in [(0.0, "#f47230"), (0.5, "#191919"), (0.75, "#6a4ce2")]:
    p = prof[("09", sh)]
    k = list(SHIFTS).index(sh)
    axb_b.plot(
        p["lt"],
        p["res"] / 1e8,
        "-o",
        color=c,
        ms=4,
        lw=1.5,
        label=f"shift {sh:g}" + (" (shipped, unlucky)" if sh == 0 else "") + f"  rms {scores['09'][k] / 1e7:.0f}e7",
    )
axb_b.set_ylabel("(Q_bin − Q_full)/ρ  [1e8]")
axb_b.legend(frameon=False, fontsize=9)

for a in (axa_t, axa_b, axb_t, axb_b):
    a.axhline(0, color="#999", lw=0.8)
    a.axvspan(*FRONT, color="#f47230", alpha=0.08, lw=0)
    a.set_xlim(*XL)
for a in (axa_b, axb_b):
    a.set_xlabel("log10 τ_Ross")
for a in (axa_t, axb_t):
    a.tick_params(labelbottom=False)

# (c) rms vs grid shift
for g, c in GROUPS.items():
    axc.plot(SHIFTS, np.array(scores[g]) / 1e7, "-o", color=c, lw=2, ms=6, label=f"group {g}")
axc.plot([0], [scores["09"][0] / 1e7], "o", ms=14, mfc="none", mec="#f47230", mew=2)
axc.annotate(
    "group 9 as shipped",
    (0, scores["09"][0] / 1e7),
    xytext=(0.06, scores["09"][0] / 1e7 + 12),
    fontsize=9,
    arrowprops=dict(arrowstyle="-", color="#666"),
)
axc.set_xlabel("grid shift [fraction of 10 km step]")
axc.set_ylabel("Q_rad rms  [1e7]")
axc.set_ylim(bottom=0)
axc.set_title("(c) rms vs grid placement (G2 binning)\nshift 0 = the shipped models", loc="left")
axc.legend(frameon=False)

for a in (axa_t, axa_b, axb_t, axb_b, axc):
    a.grid(True, alpha=0.25)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)

fig.savefig(OUT, dpi=150)
json.dump(
    {g: list(map(float, v)) for g, v in scores.items()} | {"shifts": SHIFTS.tolist()},
    open(OUT.with_suffix(".json"), "w"),
    indent=1,
)
print(f"saved {OUT}")
