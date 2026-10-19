#!/usr/bin/env python
"""Re-score every binning tree the A&A paper quotes, with the current scorer.

The manuscript's numbers were accumulated over several code states (Oct-8 sweep with
smooth_window 7, Oct-12/13 verification + freeze study, Oct-14 K4 ladder, Oct-18
12-atmosphere campaign). This script re-scores each *tracked* guillotine tree with the
present defaults (window log10(tau_Ross) in [-5, 3], smooth_window 15, min_opacity_delta
1.0) on both G2_1D and K4_p05, and computes the grey single-mean baseline rms
rms((Q_gray - Q_full)/rho) in the same window -- i.e. the "re-score on this setup"
items the paper flags before submission.

Outputs (all in runs_atm5g/):
  paper_rescore.json        scores + settings, keyed [model][tree label]
  paper_rescore_curves.npz  Q(tau) curves for the fig-2 cases on G2_1D
  paper_rescore_summary.md  human-readable digest

Run from the repo root:  PYTHONPATH=. uv run python runs_atm5g/paper_rescore.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402

WINDOW = (-5.0, 3.0)  # must match qrad_core.WINDOW

TREES = [
    ("best_436", "trees/best_436.json"),  # G2 cap-5 all-time best (Oct-12 verify seed 1)
    ("seed5g_3", "trees/seed5g_3.json"),  # campaign sweep seed 3 (4.87e7 winner)
    ("seed5g_0", "trees/seed5g_0.json"),
    ("seed5g_1", "trees/seed5g_1.json"),
    ("seed5g_2", "trees/seed5g_2.json"),
    ("seed5g_4", "trees/seed5g_4.json"),
    ("cap2_best", "trees/cap2_best.json"),
    ("cap3_best", "trees/cap3_best.json"),
    ("cap4_best", "trees/cap4_best.json"),
    ("cap6_best", "trees/cap6_best.json"),
    ("k4_cap2_best", "trees/k4_cap2_best.json"),
    ("k4_cap3_best", "trees/k4_cap3_best.json"),
    ("k4_cap4_best", "trees/k4_cap4_best.json"),
    ("k4_cap5_best", "trees/k4_cap5_best.json"),
    ("k4_cap6_best", "trees/k4_cap6_best.json"),
]
MODELS = ["G2_1D.dat", "K4_p05.dat"]
# fig-2 cases: Q(tau) curves dumped for these (on G2_1D)
CURVE_LABELS = ["best_436", "seed5g_3", "cap4_best", "cap6_best"]


def grey_baseline_rms(model: str) -> dict:
    """rms of the grey single-mean baseline against the full ODF in WINDOW."""
    ref = qc.reference(model)
    ltau, rho = ref["ltau"], ref["rho"]
    in_win = (ltau >= min(WINDOW)) & (ltau <= max(WINDOW))
    resid = (ref["q_gray"] - ref["q_full"]) / rho
    return {
        "rms": float(np.sqrt(np.mean(resid[in_win] ** 2))),
        "max_abs": float(np.abs(resid[in_win]).max()),
        "n_depth_pts": int(in_win.sum()),
    }


def main() -> None:
    trees = {label: json.loads((REPO / rel).read_text()) for label, rel in TREES}
    out = {"window": list(WINDOW), "smooth_window": 15, "min_opacity_delta": 1.0, "models": {}}
    curves = {}

    for model in MODELS:
        print(f"\n=== {model} ===", flush=True)
        qc.precompute(model)
        entry = {"grey_baseline": grey_baseline_rms(model), "trees": {}}
        for label, _rel in TREES:
            res = qc.score_binning(None, None, None, model, binning_tree=trees[label])
            entry["trees"][label] = {
                "rms": float(res["rms"]),
                "max_abs": float(res["max_abs"]),
                "int_q_pct": float(res["int_q_pct"]),
                "n_groups": int(res["n_groups"]),
                "n_bands": int(res["n_bands"]),
                "n_empty": int(res["n_empty"]),
                "assigned": int(res["assigned"]),
                "total_subbins": int(res["total_subbins"]),
            }
            if model == "G2_1D.dat" and label in CURVE_LABELS:
                curves[f"q_{label}"] = np.asarray(res["q"], dtype=float)
            if model == "G2_1D.dat":
                curves["ltau"] = np.asarray(res["ltau"], dtype=float)
                curves["rho"] = np.asarray(res["rho"], dtype=float)
                curves["q_full"] = np.asarray(res["q_full"], dtype=float)
                curves["q_gray"] = np.asarray(res["q_gray"], dtype=float)
            print(
                f"  {label:<14} rms={res['rms']:.4e}  n_empty={res['n_empty']}  int_Q={res['int_q_pct']:+.2f}%",
                flush=True,
            )
        out["models"][model] = entry

    (HERE / "paper_rescore.json").write_text(json.dumps(out, indent=1))
    np.savez(HERE / "paper_rescore_curves.npz", **curves)

    # ---- digest -------------------------------------------------------------
    lines = [
        "# Paper re-score with the current scorer",
        "",
        "window log10(tau_Ross) in [-5, 3]; smooth_window 15; min_opacity_delta 1.0",
        "",
    ]
    for model in MODELS:
        e = out["models"][model]
        lines.append(f"## {model}")
        lines.append("")
        g = e["grey_baseline"]
        lines.append(f"grey single-mean baseline: rms = {g['rms']:.4e}  (max|dQ/rho| = {g['max_abs']:.3e})")
        lines.append("")
        lines.append("| tree | rms | n_groups | n_bands | n_empty | int_Q dev |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for label, _ in TREES:
            t = e["trees"][label]
            lines.append(
                f"| {label} | {t['rms']:.4e} | {t['n_groups']} | {t['n_bands']} | "
                f"{t['n_empty']} | {t['int_q_pct']:+.2f}% |"
            )
        lines.append("")
    lines.append("Cross tests (G2 trees on K4 and vice versa) are implicit in the two tables above.")
    lines.append("")
    (HERE / "paper_rescore_summary.md").write_text("\n".join(lines))
    print("\nwrote paper_rescore.json / paper_rescore_curves.npz / paper_rescore_summary.md", flush=True)


if __name__ == "__main__":
    main()
