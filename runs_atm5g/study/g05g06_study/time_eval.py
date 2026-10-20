"""B-study: measure realistic score_binning cost on mean_atmosphere_group_05 in one warm process.

Runs: precompute('mean_atmosphere_group_05.dat'), then ~20 score_binning calls (one fixed
tree + small perturbations of a cut), timing each. Prints seconds/eval.
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

import qrad_core  # noqa: E402
import qrad_optimize as qo  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
WINDOW = ((-0.63, 7.0), (3.0, 5.0))


def main():
    t0 = time.perf_counter()
    inv = qrad_core.precompute(MODEL)
    qrad_core.reference(MODEL)
    t_pre = time.perf_counter() - t0
    print(f"precompute+reference: {t_pre:.2f} s", flush=True)
    print(
        f"n subbins: {inv['sub_tau'].size}  tau coords range: {inv['sub_tau'].min():.4f}..{inv['sub_tau'].max():.4f}",
        flush=True,
    )

    # Fixed 5-leaf tree: tau cuts at quarter points of the window.
    lo, hi = WINDOW[0]
    base_cuts = [lo + (hi - lo) * k / 5 for k in range(1, 5)]
    tree = qo.tree_from_lpt(list(base_cuts), [])
    tree = qo.tree_from_lpt(list(base_cuts), [])
    times = []
    rms = []
    for i in range(20):
        # small perturbation of one cut (cycle through them)
        c = list(base_cuts)
        j = i % 4
        c[j] = c[j] + 0.01 * (1 if i < 10 else -1)
        tree = qo.tree_from_lpt(c, [])
        t1 = time.perf_counter()
        r = qrad_core.score_binning(None, None, None, model=MODEL, window=WINDOW, binning_tree=tree)
        dt = time.perf_counter() - t1
        times.append(dt)
        rms.append(r["rms"])
    import statistics

    print(f"n calls: {len(times)}")
    print(
        f"mean s/eval: {statistics.mean(times):.3f}  median: {statistics.median(times):.3f}  "
        f"min: {min(times):.3f}  max: {max(times):.3f}"
    )
    print(f"rms range: {min(rms):.4e} .. {max(rms):.4e}")
    print("KEYS:", sorted(r.keys()))


if __name__ == "__main__":
    main()
