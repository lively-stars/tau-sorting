"""Cross-score the root-released trees on both atmospheres (feeds fig9 + Sect. 6).

Reads runs_atm5g/root_release_refine.json + root_release_trees/, scores every
refined tree on G2_1D and K4_p05, and writes root_release_cross.json with the
same cap-major layout the paper's cross section uses.

Run from the repo root:  uv run python runs_atm5g/root_release_cross.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402

WINDOW = (-5.0, 3.0)
MODELS = ["G2_1D.dat", "K4_p05.dat"]


def sc(tree, model):
    r = qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=15)
    return r["rms"]


def main():
    refined = json.load(open(HERE / "root_release_refine.json"))
    trees = {
        Path(r["file"]).stem: json.load(open(HERE / "root_release_trees" / f"{Path(r['file']).stem}_rootrelease.json"))
        for r in refined
    }

    out = {}
    for name, tree in trees.items():
        out[name] = {}
        for model in MODELS:
            out[name][model] = sc(tree, model)
        print(f"{name:28s} G2={out[name]['G2_1D.dat']:.4e}  K4={out[name]['K4_p05.dat']:.4e}", flush=True)

    json.dump(out, open(HERE / "root_release_cross.json", "w"), indent=1)

    print()
    print("G2 ladder (cap -> G2 native / K4 native scored on G2)")
    for cap in range(2, 7):
        g = out.get(f"cap{cap}_best", {}).get("G2_1D.dat")
        k = out.get(f"k4_cap{cap}_best", {}).get("G2_1D.dat")
        print(f"  cap {cap}: {g:.4e} / {k:.4e}" if g and k else f"  cap {cap}: -")
    print("K4 ladder (cap -> K4 native / G2 native scored on K4)")
    for cap in range(2, 7):
        g = out.get(f"cap{cap}_best", {}).get("K4_p05.dat")
        k = out.get(f"k4_cap{cap}_best", {}).get("K4_p05.dat")
        print(f"  cap {cap}: {g:.4e} / {k:.4e}" if g and k else f"  cap {cap}: -")


if __name__ == "__main__":
    main()
