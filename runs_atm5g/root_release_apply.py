"""Apply the optimizer's root-release phase to every archived tree.

The phase is the last thing `optimize_qrad` does, so applying it to an archived final
tree is identical to having run it in-line (validated against in-line re-runs). This
script uses the optimizer's own `release_root_cut` / `_release_root_scan` /
`_block_fixed_point_tree`, i.e. exactly the phase code, including the min-gap
feasibility guard.

Writes runs_atm5g/root_release_v2.json (+ the released trees under
runs_atm5g/root_release_trees_v2/).

Run from the repo root:  uv run python runs_atm5g/root_release_apply.py
"""

import copy
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402
import qrad_optimize as qo  # noqa: E402

WINDOW = (-5.0, 3.0)
RELEASE_EVALS = 80


def sc(tree, model):
    return qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=15)["rms"]


def model_for(path):
    name = Path(path).name
    if name.startswith("K4") or name.startswith("k4"):
        return "K4_p05.dat"
    if name.startswith("mean_atmosphere"):
        return name.rsplit("_s", 1)[0] + ".dat"
    return "G2_1D.dat"


def apply_release(tree, model):
    """Run the exact final phase: release, scan+polish the staged cut, then block polish."""
    tree = copy.deepcopy(tree)
    state = {"n_evals": 0}

    def cost(t):
        state["n_evals"] += 1
        return sc(t, model)

    budget = qo._Budget(max_evals=RELEASE_EVALS, max_seconds=900.0, state=state, t0=time.perf_counter())
    cfg = qo._Cfg()
    path = qo.release_root_cut(tree)
    if path is None:
        return tree, sc(tree, model), 0
    best = cost(tree)
    tree, best = qo._release_root_scan(
        tree,
        path,
        cost,
        cfg=cfg,
        budget=budget,
        min_gap_tau=qo.MIN_GAP_TAU,
        min_gap_lam=qo.MIN_GAP_LAM,
        best=best,
    )
    tree, best = qo._block_fixed_point_tree(
        tree,
        cost,
        cfg=cfg,
        budget=budget,
        min_gap_tau=qo.MIN_GAP_TAU,
        min_gap_lam=qo.MIN_GAP_LAM,
    )
    return tree, float(best), state["n_evals"]


def main():
    files = sorted(glob.glob(str(REPO / "trees/*.json")))
    files += sorted(glob.glob(str(REPO / "trees/atm5g/*.json")))

    rows = []
    outdir = HERE / "root_release_trees_v2"
    outdir.mkdir(exist_ok=True)
    for path in files:
        rel = str(Path(path).relative_to(REPO))
        model = model_for(rel)
        if not (REPO / "models" / model).exists():
            print(f"skip {rel}: model {model} not found", flush=True)
            continue
        tree = json.load(open(path))
        before = sc(tree, model)
        released, after, n = apply_release(tree, model)
        gain = 100.0 * (before - after) / before
        # name: keep the tree's directory to avoid collisions (trees/ vs trees/atm5g/)
        stem = rel.replace("/", "__").replace(".json", "")
        json.dump(released, open(outdir / f"{stem}.json", "w"), indent=1)
        rows.append(
            {
                "file": rel,
                "model": model,
                "rms_before": before,
                "rms_after": after,
                "gain_pct": gain,
                "release_evals": n,
                "tree_file": str((outdir / f"{stem}.json").relative_to(REPO)),
                "root_before": json.load(open(path))["root"],
                "root_at_after": released["root"].get("at") if released["root"].get("axis") == "tau" else None,
            }
        )
        print(f"{rel:48s} {before:.4e} -> {after:.4e}  {gain:+6.1f}%  ({n} evals)", flush=True)

    json.dump(rows, open(HERE / "root_release_v2.json", "w"), indent=1)
    gains = sorted(r["gain_pct"] for r in rows)
    improved = [g for g in gains if g > 0.1]
    print()
    print(f"trees: {len(rows)}  improved(>0.1%): {len(improved)}")
    print(f"gain: median {gains[len(gains) // 2]:.1f}%  mean {sum(gains) / len(gains):.1f}%  max {gains[-1]:.1f}%")
    print(f"mean evals: {sum(r['release_evals'] for r in rows) / len(rows):.0f}")


if __name__ == "__main__":
    main()
