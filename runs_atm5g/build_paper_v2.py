"""Rebuild every number the manuscript quotes, with the root-release phase applied.

Pipeline:
  1. apply the optimizer's final root-release phase to every archived tree
     (same code path as `optimize_qrad`; feasibility-guarded);
  2. score each released tree on G2_1D and K4_p05;
  3. pick each atmosphere's campaign winner among its released seeds;
  4. build the 12x12 cross-atmosphere matrix from those winners;
  5. score the freeze-top A/B pair with the release applied;
  6. write runs_atm5g/paper_v2.json + paper_v2.md.

Run from the repo root:  uv run python runs_atm5g/build_paper_v2.py
"""

import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import qrad_core as qc  # noqa: E402
from runs_atm5g.root_release_apply import apply_release as _apply_release  # noqa: E402
from runs_atm5g.root_release_apply import sc as _sc  # noqa: E402

WINDOW = (-5.0, 3.0)
MODELS = ["G2_1D.dat", "K4_p05.dat"]
ATMS = [
    "G2_1D",
    "K4_p05",
    "mean_atmosphere_group_01",
    "mean_atmosphere_group_02",
    "mean_atmosphere_group_03",
    "mean_atmosphere_group_04",
    "mean_atmosphere_group_05",
    "mean_atmosphere_group_06",
    "mean_atmosphere_group_07",
    "mean_atmosphere_group_08",
    "mean_atmosphere_group_09",
    "mean_atmosphere_group_10",
]
LABELS = ["G2", "K4"] + [f"g{i:02d}" for i in range(1, 11)]


def model_for(path):
    name = Path(path).name
    if name.startswith("K4") or name.startswith("k4"):
        return "K4_p05.dat"
    if name.startswith("mean_atmosphere"):
        return name.rsplit("_s", 1)[0] + ".dat"
    return "G2_1D.dat"


def score(tree, model):
    r = qc.score_binning(None, None, None, model, binning_tree=tree, window=WINDOW, smooth_window=15)
    return {
        "rms": float(r["rms"]),
        "max_abs": float(r["max_abs"]),
        "int_q_pct": float(r["int_q_pct"]),
        "n_groups": int(r["n_groups"]),
        "n_bands": int(r["n_bands"]),
        "n_empty": int(r["n_empty"]),
    }


def main():
    files = sorted(glob.glob(str(REPO / "trees/*.json")))
    files += sorted(glob.glob(str(REPO / "trees/atm5g/*.json")))

    outdir = HERE / "released_trees"
    outdir.mkdir(exist_ok=True)
    released = {}
    rows = []
    t_start = time.time()
    for i, path in enumerate(files, 1):
        rel = str(Path(path).relative_to(REPO))
        model = model_for(rel)
        if not (REPO / "models" / model).exists():
            continue
        tree = json.load(open(path))
        stem = rel.replace("/", "__").replace(".json", "")
        released_path = outdir / f"{stem}.json"
        if released_path.exists():
            # resume: the release is deterministic and already on disk
            rel_tree = json.load(open(released_path))
            before = _sc(tree, model)
            after = _sc(rel_tree, model)
            n = -1
        else:
            before = _sc(tree, model)
            rel_tree, after, n = _apply_release(tree, model)
            json.dump(rel_tree, open(released_path, "w"), indent=1)
        released[rel] = rel_tree
        rows.append({"file": rel, "model": model, "before": before, "after": after, "evals": n})
        print(
            f"[{i:2d}/{len(files)}] {rel:48s} {before:.4e} -> {after:.4e}  {n:2d} ev  ({time.time() - t_start:.0f}s)",
            flush=True,
        )

    # ---- per-tree scores on both atmospheres (plus each tree's native one) --
    tree_scores = {}
    for rel, tree in released.items():
        models = set(MODELS) | {model_for(rel)}
        tree_scores[rel] = {m: score(tree, m) for m in sorted(models)}
        print(f"scored {rel}", flush=True)

    # ---- campaign winners per atmosphere -------------------------------------
    winners = {}
    for atm in ATMS:
        if atm in ("G2_1D", "K4_p05"):
            cands = ["trees/best_436.json"] if atm == "G2_1D" else ["trees/atm5g/K4_p05_s2.json"]
        else:
            cands = [f"trees/atm5g/{atm}_s{s}.json" for s in (0, 1, 2)]
        cands = [c for c in cands if c in released]
        best = min(cands, key=lambda c: tree_scores[c][f"{atm}.dat"]["rms"])
        winners[atm] = {"tree": best, "rms": tree_scores[best][f"{atm}.dat"]["rms"]}
        print(f"winner {atm:28s} {best:44s} {winners[atm]['rms']:.4e}", flush=True)

    # ---- 12x12 matrix ---------------------------------------------------------
    matrix = {"atms": ATMS, "labels": LABELS, "rms": {}}
    for atm, lab in zip(ATMS, LABELS):
        tree = released[winners[atm]["tree"]]
        matrix["rms"][lab] = {}
        for target, tlab in zip(ATMS, LABELS):
            matrix["rms"][lab][tlab] = score(tree, f"{target}.dat")["rms"]
        print(f"matrix row {lab} done", flush=True)

    # ---- freeze-top A/B -------------------------------------------------------
    nofreeze = {}
    for s in (0, 1, 2):
        p = f"runs_freezetop/nofreeze_G2_s{s}.json"
        tree = json.load(open(REPO / p))
        rel_tree, after, n = _apply_release(tree, "G2_1D.dat")
        nofreeze[s] = {"before": _sc(tree, "G2_1D.dat"), "after": after, "evals": n}
        json.dump(rel_tree, open(outdir / f"nofreeze_G2_s{s}.json", "w"), indent=1)
        print(f"freeze A/B s{s}: {nofreeze[s]['before']:.4e} -> {after:.4e}", flush=True)

    # ---- write ---------------------------------------------------------------
    payload = {
        "window": list(WINDOW),
        "smooth_window": 15,
        "release_phase": {"evals": 80, "span": 1.0, "step": 0.1},
        "trees": rows,
        "scores": tree_scores,
        "winners": winners,
        "matrix": matrix,
        "nofreeze": nofreeze,
    }
    (HERE / "paper_v2.json").write_text(json.dumps(payload, indent=1))

    lines = ["# Paper numbers with the root-release phase", "", "window [-5,3], smooth_window 15", ""]
    lines.append("| tree | before | after | gain | evals |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['file']} | {r['before']:.3e} | {r['after']:.3e} | "
            f"{100 * (r['before'] - r['after']) / r['before']:+.1f}% | {r['evals']} |"
        )
    lines += ["", "## winners", ""]
    for atm in ATMS:
        lines.append(f"- {atm}: {winners[atm]['tree']} = {winners[atm]['rms']:.3e}")
    (HERE / "paper_v2.md").write_text("\n".join(lines) + "\n")
    print(f"wrote paper_v2.json / paper_v2.md in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
