#!/usr/bin/env python3
"""Split ablation: how the *rule* that places the opacity-segment boundaries
affects the Q_rad residual, on a fixed tiling.

The paper (Sect. 4.3) claims that "fixed-fraction alternatives (equal-count,
equal-log-width, two or four segments) all score 8.9e7 to 2.5e8 on the
winner", and the Conclusions claim that "a fourth segment never pays".  There
was no artifact for those numbers in the repository, and the shipped code
could not even produce a 2- or 4-segment split.  This script produces them.

Scored on the released tilings (the same trees the paper quotes), with the
paper's objective (rms of the Q_rad residual over log10(tau_Ross) in
[-5, 3]) and the paper's two smooth windows (15 = the current default, 7 =
the window some of the paper's numbers were logged at).

Usage:
    uv run python runs_atm5g/bandsplit/run_split_ablation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import qrad_core  # noqa: E402

OUT_JSON = HERE / "split_ablation.json"
OUT_MD = HERE / "split_ablation.md"

MODEL = "G2_1D.dat"
WINDOW = (-5.0, 3.0)
TREES = {
    "trees__best_436": "trees/released/trees__best_436.json",
    "trees__seed5g_3": "trees/released/trees__seed5g_3.json",
}
SMOOTH_WINDOWS = (15, 7)
# (label, split_mode, n_splits, rank_mode)
RULES = [
    ("fitted N=2", "fitted", 2, "weighted"),
    ("fitted N=3 (control)", "fitted", 3, "weighted"),
    ("fitted N=4", "fitted", 4, "weighted"),
    ("fitted N=5", "fitted", 5, "weighted"),
    ("equal-count N=2", "equal_count", 2, "weighted"),
    ("equal-count N=3", "equal_count", 3, "weighted"),
    ("equal-count N=4", "equal_count", 4, "weighted"),
    ("equal-log-width N=2", "equal_log_width", 2, "weighted"),
    ("equal-log-width N=3", "equal_log_width", 3, "weighted"),
    ("equal-log-width N=4", "equal_log_width", 4, "weighted"),
    ("fitted N=3, raw-kappa rank", "fitted", 3, "raw_kappa"),
    ("fitted N=4, raw-kappa rank", "fitted", 4, "raw_kappa"),
]


def main() -> int:
    qrad_core.precompute(MODEL)
    rows = []
    for tag, rel in TREES.items():
        path = REPO / rel
        if not path.exists():
            print(f"[ablation] SKIP {tag}: {rel} missing", flush=True)
            continue
        with open(path) as fh:
            tree = json.load(fh)
        for smooth in SMOOTH_WINDOWS:
            for label, mode, ns, rank in RULES:
                r = qrad_core.score_binning(
                    None,
                    None,
                    None,
                    MODEL,
                    binning_tree=tree,
                    n_splits=ns,
                    split_mode=mode,
                    rank_mode=rank,
                    window=WINDOW,
                    smooth_window=smooth,
                )
                rows.append(
                    {
                        "tree": rel,
                        "tree_tag": tag,
                        "rule": label,
                        "split_mode": mode,
                        "rank_mode": rank,
                        "n_splits": ns,
                        "smooth_window": smooth,
                        "n_groups": int(r["n_groups"]),
                        "n_bands": int(r["n_bands"]),
                        "rms": float(r["rms"]),
                        "max_abs": float(r["max_abs"]),
                        "n_empty": int(r["n_empty"]),
                    }
                )
                print(
                    f"[ablation] {tag} m={smooth} {label}: rms={r['rms']:.4e} bands={r['n_bands']}",
                    flush=True,
                )

    payload = {
        "setup": {
            "model": MODEL,
            "window": list(WINDOW),
            "objective": "rms of (Q_rad^bin - Q_rad^full)/rho over log10(tau_Ross) in [-5, 3]",
            "trees": TREES,
            "rules": [r[0] for r in RULES],
            "smooth_windows": list(SMOOTH_WINDOWS),
        },
        "rows": rows,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")

    lines = [
        "# Split ablation: the rule that places the opacity-segment boundaries",
        "",
        "Rms of the Q_rad residual over log10(tau_Ross) in [-5, 3]; lower is better.",
        "Fixed tiling (the released trees), only the split rule changes.",
        "",
    ]
    for tag in TREES:
        lines.append(f"## {tag}")
        lines.append("")
        lines.append("| rule | smooth window | bands | rms |")
        lines.append("| --- | --- | --- | --- |")
        for row in rows:
            if row["tree_tag"] != tag:
                continue
            lines.append(f"| {row['rule']} | {row['smooth_window']} | {row['n_bands']} | {row['rms']:.4e} |")
        lines.append("")
        # summary: the control, the raw-kappa variant and the range of the alternatives
        for smooth in SMOOTH_WINDOWS:
            sel = [r for r in rows if r["tree_tag"] == tag and r["smooth_window"] == smooth]
            ctrl = next((r for r in sel if r["rule"] == "fitted N=3 (control)"), None)
            raw = next((r for r in sel if r["rule"] == "fitted N=3, raw-kappa rank"), None)
            alts = [
                r
                for r in sel
                if r["rule"] not in ("fitted N=3 (control)", "fitted N=3, raw-kappa rank")
                and r["rank_mode"] == "weighted"
            ]
            if ctrl is None or not alts:
                continue
            lo = min(r["rms"] for r in alts)
            hi = max(r["rms"] for r in alts)
            lines.append(
                f"* {tag}, smooth window {smooth}: control (fitted, 3 segments) {ctrl['rms']:.4e}"
                + (f", raw-kappa rank {raw['rms']:.4e}" if raw else "")
                + f"; the fixed-fraction alternatives span {lo:.4e} to {hi:.4e} "
                f"(a factor {lo / ctrl['rms']:.1f} to {hi / ctrl['rms']:.1f} above the control)."
            )
        lines.append("")
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[ablation] wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
