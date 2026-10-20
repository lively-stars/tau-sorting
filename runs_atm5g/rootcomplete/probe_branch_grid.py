"""Probe: which branch allocation grid finds the g05 basin, and at what cost?

The root-complete branch of `qrad_optimize.py` searches the allocation with the staged
bottom-region fine grid, re-rooted at the branch's root cut. The grid's cost dominates the
branch budget, so this probe measures, for a few grid resolutions, the rms a branch reaches
on the mean stratification g05 -- the atmosphere whose staged search misses the optimum by
66%. It is the measurement behind the branch budget used in the runs
(`--root-alloc-lam-lo/--root-alloc-lam-hi/--root-alloc-dtau`).

Run from the repo root:  uv run python runs_atm5g/rootcomplete/probe_branch_grid.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import time  # noqa: E402

import qrad_core as qc  # noqa: E402
import qrad_optimize as qo  # noqa: E402

M = "mean_atmosphere_group_05.dat"
qc.precompute(M)
ev, state = qo.make_evaluator(M, window=(-5.0, 3.0), smooth_window=15)


def cost(t):
    return ev(binning_tree=t)[0]


cfg = qo._Cfg()
for lam_lo, lam_hi, dlam, dtau, bud in [
    (3.7, 3.9, 0.1, 0.2, 220),
    (3.5, 4.0, 0.1, 0.2, 400),
    (3.7, 3.9, 0.1, 0.3, 300),
]:
    for p in (4.0834, 4.3804):
        n0 = state["n_evals"]
        t0 = time.perf_counter()
        b = qo._Budget(max_evals=n0 + bud, max_seconds=1e9, state=state, t0=t0)
        tree, c = qo._root_branch_search(
            qo.root_tau_branch_seed(p, (-0.63, 7.0), (3.0, 5.0)),
            cost,
            cfg=cfg,
            budget=b,
            min_gap_tau=0.15,
            min_gap_lam=0.10,
            max_groups=5,
            beam_width=3,
            beam_positions=(0.35, 0.5, 0.65),
            beam_leaves=4,
            grow_tol=0.0,
            explore=0.0,
            explore_rounds=0,
            alloc="grid",
            alloc_mirror=False,
            alloc_lam_lo=lam_lo,
            alloc_lam_hi=lam_hi,
            alloc_dlam=dlam,
            alloc_tau_lo=0.4,
            alloc_tau_hi=2.2,
            alloc_dtau=dtau,
        )
        print(
            f"PROBE lam[{lam_lo},{lam_hi}] dlam={dlam} dtau={dtau} budget={bud} p={p}: "
            f"rms={c:.4e} evals={state['n_evals'] - n0} time={time.perf_counter() - t0:.0f}s",
            flush=True,
        )
