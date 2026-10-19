"""Root-release sweep over every tracked winning tree.

The staged pipeline freezes the root tau cut and never revisits it. This script
sweeps only that cut (+-0.5 in 0.1 steps) on already-final trees and records the
gain, so the paper can decide whether a final root-release phase is worth it.

Run from the repo root:  uv run python runs_atm5g/root_release_sweep.py
"""

import copy
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402

WINDOW = (-5.0, 3.0)


def sc(tree, model):
    return qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=15)["rms"]


def tau_roots(tree):
    """All tau nodes at the top two levels (candidates for a root release)."""
    out = []

    def walk(node, depth):
        if node.get("leaf") or depth > 1:
            return
        if node["axis"] == "tau":
            out.append(node)
        walk(node["lo"], depth + 1)
        walk(node["hi"], depth + 1)

    walk(tree["root"], 0)
    return out


def model_for(path):
    name = Path(path).name
    if name.startswith("K4") or name.startswith("k4"):
        return "K4_p05.dat"
    if name.startswith("mean_atmosphere"):
        return name.replace("_s0.json", ".dat").replace("_s1.json", ".dat").replace("_s2.json", ".dat")
    return "G2_1D.dat"


def main():
    files = sorted(glob.glob(str(REPO / "trees/*.json")))
    files += sorted(glob.glob(str(REPO / "trees/atm5g/G2_1D_s*.json")))
    files += sorted(glob.glob(str(REPO / "trees/atm5g/K4_p05_s*.json")))

    rows = []
    for path in files:
        rel = str(Path(path).relative_to(REPO))
        model = model_for(rel)
        if not (REPO / "models" / model).exists():
            print(f"skip {rel}: model {model} not found", flush=True)
            continue
        tree = json.load(open(path))
        nodes = tau_roots(tree)
        if not nodes:
            print(f"skip {rel}: no top-level tau cut (lambda root)", flush=True)
            continue
        base = sc(copy.deepcopy(tree), model)
        at0 = float(nodes[0]["at"])
        best = (base, at0)
        for d in (-0.5, -0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5):
            cand = copy.deepcopy(tree)
            tau_roots(cand)[0]["at"] = round(at0 + d, 2)
            s = sc(cand, model)
            if s < best[0]:
                best = (s, round(at0 + d, 2))
        gain = 100.0 * (base - best[0]) / base
        rows.append(
            {
                "file": rel,
                "model": model,
                "root_tau_before": at0,
                "rms_before": base,
                "rms_after": best[0],
                "root_tau_after": best[1],
                "gain_pct": gain,
            }
        )
        print(
            f"{rel:45s} {base:.4e} @{at0:5.2f} -> {best[0]:.4e} @{best[1]:5.2f}  {gain:+6.1f}%",
            flush=True,
        )

    out = HERE / "root_release_sweep.json"
    json.dump(rows, open(out, "w"), indent=1)
    gains = [r["gain_pct"] for r in rows if r["gain_pct"] > 0.1]
    print()
    print(f"trees swept: {len(rows)}  improved: {len(gains)}")
    if gains:
        gains.sort()
        print(f"gain when positive: min {gains[0]:.1f}%  median {gains[len(gains) // 2]:.1f}%  max {gains[-1]:.1f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
