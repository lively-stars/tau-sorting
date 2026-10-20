"""Study A, demo 2 (fixed): (i) extra tau threshold -> i_bot changes but the FINAL band mask (and
rms) may not; (ii) per-band evaluation cost; (iii) polish step reach vs canonical class density.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

REPO = "/Users/cernetic/tau-sorting/tau-sorting"
TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402

import qrad_core as qc  # noqa: E402
import tausort as ts  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
OUT = {}


def ph(bi):
    return hashlib.blake2s(np.asarray(bi, np.int32).tobytes(), digest_size=8).hexdigest()[:10]


def tau_tree(at):
    return {
        "window_tau": [-0.63, 7.0],
        "window_lam": [3.0, 5.0],
        "root": {"axis": "tau", "at": float(at), "lo": {"leaf": True}, "hi": {"leaf": True}},
    }


def main():
    inv = qc.precompute(MODEL)
    x = np.asarray(inv["bin_x_all"], float)
    y = np.asarray(inv["bin_y_all"], float)
    tau_ross = np.asarray(inv["tau_ross"], float)
    tau_full = np.concatenate(([0.0], tau_ross))
    inp = (y >= -0.63) & (y < 7.0) & (x >= 3.0) & (x < 5.0)
    yw = np.unique(y[inp])
    xw = np.unique(x[inp])
    with np.errstate(divide="ignore"):
        thr = np.unique(-np.log10(tau_full))
    thr = thr[np.isfinite(thr)]
    thr_win = thr[(thr > -0.63) & (thr < 7.0)]
    extra = sorted(set(thr_win.tolist()) - set(yw.tolist()))
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))
    OUT["geometry"] = dict(
        n_y_in=yw.size, n_thr_in=thr_win.size, n_extra=len(extra), extra=extra, n_x_in=xw.size, clamped_top=clamped_top
    )

    # --- (i) extra threshold: same leaf partition, i_bot changes, final mask? ---------
    runs = []
    t0 = extra[0]
    lo = max([v for v in yw.tolist() if v < t0])
    hi = min([v for v in yw.tolist() if v >= t0])
    for at in (lo + 1e-6, t0 - 1e-6, t0 + 1e-6, hi - 1e-6):
        tree = tau_tree(at)
        r = qc.score_binning(None, None, None, MODEL, binning_tree=tree)
        gt, _gl = ts.build_group_specs_tree(tree["root"], [clamped_top, 7.0], [3.0, 5.0])
        sp = ts.sort_weighted_opacity_per_tau_bin(
            atm=inv["atm"],
            odf=inv["odf"],
            interpolated_opacity=inv["interpolated_opacity"],
            tau_rosseland=inv["tau_ross"],
            band_index=r["band_index"],
            group_tau_edges=gt,
            wavelength_grid_subbins_centers=inv["wl_centers"],
            write_debug_json=False,
            verbose=False,
        )
        mask = ts.build_split_band_index(
            sp,
            n_subbin_points=len(r["band_index"]),
            n_groups=gt.shape[0],
            n_splits=3,
            smooth_window=15,
            min_opacity_delta=1.0,
        )
        runs.append(
            dict(
                at=at,
                rms=r["rms"],
                leaf_part=ph(r["band_index"]),
                mask=ph(mask),
                i_bot=[sp[g]["i_bot"] for g in sp if not sp[g].get("empty", False)],
                i_top=[sp[g]["i_top"] for g in sp if not sp[g].get("empty", False)],
                members=r["members"][:6].tolist(),
            )
        )
    OUT["extra_threshold_runs"] = runs
    for e in runs:
        print(
            f"   at={e['at']:.6f} rms={e['rms']:.6e} leaf_part={e['leaf_part']} mask={e['mask']} "
            f"i_bot={e['i_bot']} i_top={e['i_top']}"
        )

    # --- (iii) polish step reach vs canonical class density --------------------------
    dtau = np.diff(thr_win)
    dxw = np.diff(xw)
    OUT["polish_reach"] = dict(
        tau_classes=int(thr_win.size - 1),
        tau_width_median=float(np.median(dtau)),
        tau_width_max=float(dtau.max()),
        tau_classes_gt_010=int((dtau > 0.10).sum()),
        tau_classes_gt_005=int((dtau > 0.05).sum()),
        lam_classes=int(xw.size - 1),
        lam_width_median=float(np.median(dxw)),
        lam_classes_per_002_step=float(0.02 / np.median(dxw)),
        lam_positions_in_window_float=float(5.0 - 3.0),
        polish_steps=[0.10, 0.05, 0.02],
    )
    print("   polish reach:", json.dumps(OUT["polish_reach"]))

    # --- (ii) per-band cost ---------------------------------------------------------
    pre = dict(inv["band_pre"])
    pre.update(odf_submajor=inv["odf_submajor"], cont_submajor=inv["cont_submajor"], kappa_total=inv["kappa_total"])
    bi = np.where(inp, 0, -1).astype(np.int32)
    t0 = time.perf_counter()
    res = ts.calculate_tau_bin_opacities(odf=inv["odf"], cont=inv["cont"], band_index=bi, n_bins=1, pre=pre)
    t_ba = time.perf_counter() - t0
    mixed = np.asarray(res["kappa_mixed"])[:, :, 0]
    bband = np.asarray(res["B_band"])[:, 0]
    lt = np.asarray(inv["lt"]).astype(int)
    lp = np.asarray(inv["lp"]).astype(int)
    kz = np.exp(np.log(mixed)[lt, lp])[np.newaxis, :]
    bz = np.exp(np.log(bband)[lt])[np.newaxis, :]
    z, rho, _p, _t = qc._atm_rt(inv)
    from rte import Solver

    t0 = time.perf_counter()
    s = Solver(z=z, rho=rho, kappa=kz, S=bz, nmu=qc.NMU)
    s.solve_rte()
    s.get_Q()
    t_rte = time.perf_counter() - t0
    t0 = time.perf_counter()
    qc.score_binning(None, None, None, MODEL, binning_tree=tau_tree(1.87))
    t_full = time.perf_counter() - t0
    OUT["band_cost"] = dict(
        band_average_1band_s=round(t_ba, 4), rte_1band_s=round(t_rte, 5), full_15band_score_s=round(t_full, 3)
    )
    print("   band cost:", json.dumps(OUT["band_cost"]))

    with open(os.path.join(TMP, "A_demo2.json"), "w") as fh:
        json.dump(OUT, fh, indent=1)
    print("[done] A_demo2.json")


if __name__ == "__main__":
    main()
