"""Refine the root-release sweep: coordinate-descent the root tau cut to a fine grid.

The coarse sweep in root_release_sweep.py steps 0.1 and understates the gain
(best_436 reaches 4.1189e7 at 3.42 on the coarse grid but 4.0399e7 at 3.47).
This script takes each tree that improved and descends the root cut with
ADJUST_STEPS-style shrinking steps, then optionally polishes the adjacent
interior tau cuts jointly.

Run from the repo root:  uv run python runs_atm5g/root_release_refine.py
"""

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402

WINDOW = (-5.0, 3.0)
STEPS = (0.10, 0.05, 0.02, 0.01)
TOL = 1e-9


def sc(tree, model):
    return qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=15)["rms"]


def tau_nodes_top(tree, depth_max=2):
    out = []

    def walk(node, depth):
        if node.get("leaf") or depth > depth_max:
            return
        if node["axis"] == "tau":
            out.append(node)
        walk(node["lo"], depth + 1)
        walk(node["hi"], depth + 1)

    walk(tree["root"], 0)
    return out


def root_node(tree):
    return tau_nodes_top(tree, 0)[0]


def descend(tree, model, node_getter, steps=STEPS, evals=None):
    """Coordinate-descend one cut position with shrinking steps. Returns (tree, rms)."""
    best = sc(tree, model)
    if evals is not None:
        evals[0] += 1
    for step in steps:
        improved = True
        while improved:
            improved = False
            node = node_getter(tree)
            at = float(node["at"])
            for d in (-1.0, 1.0):
                cand = copy.deepcopy(tree)
                node_getter(cand)["at"] = round(at + d * step, 4)
                s = sc(cand, model)
                if evals is not None:
                    evals[0] += 1
                if s < best - TOL:
                    best, tree, improved = s, cand, True
                    break
    return tree, best


def main():
    coarse = json.load(open(HERE / "root_release_sweep.json"))
    rows = []
    for row in coarse:
        path = REPO / row["file"]
        model = row["model"]
        tree = json.load(open(path))
        evals = [0]

        # start from the coarse winner (or the frozen position if the coarse grid found nothing)
        root_node(tree)["at"] = row["root_tau_after"] if row["gain_pct"] >= 0.1 else row["root_tau_before"]
        tree, rms = descend(tree, model, root_node, evals=evals)

        # optional: joint polish of the other top-level tau cuts
        nodes = tau_nodes_top(tree, 2)
        for idx in range(1, len(nodes)):
            tree, rms = descend(tree, model, lambda t, i=idx: tau_nodes_top(t, 2)[i], evals=evals)
        # and the root again, after the others moved
        tree, rms = descend(tree, model, root_node, evals=evals)

        gain = 100.0 * (row["rms_before"] - rms) / row["rms_before"]
        rows.append(
            {
                **row,
                "rms_refined": rms,
                "root_tau_refined": float(root_node(tree)["at"]),
                "gain_refined_pct": gain,
                "refine_evals": evals[0],
                "tree": tree,
            }
        )
        print(
            f"{row['file']:45s} {row['rms_before']:.4e} -> {rms:.4e} "
            f"@root={float(root_node(tree)['at']):5.2f}  {gain:+6.1f}%  ({evals[0]} evals)",
            flush=True,
        )

    json.dump(rows, open(HERE / "root_release_refine.json", "w"), indent=1)
    # also write the refined trees for reuse
    outdir = HERE / "root_release_trees"
    outdir.mkdir(exist_ok=True)
    for row in rows:
        name = Path(row["file"]).stem
        json.dump(row["tree"], open(outdir / f"{name}_rootrelease.json", "w"), indent=1)

    gains = sorted(r["gain_refined_pct"] for r in rows)
    print()
    print(f"refined {len(rows)} trees")
    print(f"gain: min {gains[0]:.1f}%  median {gains[len(gains) // 2]:.1f}%  max {gains[-1]:.1f}%")
    print(f"mean evals per tree: {sum(r['refine_evals'] for r in rows) / len(rows):.0f}")


if __name__ == "__main__":
    main()
