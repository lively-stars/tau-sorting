"""Study C / phase F: post-process a D_<tag>.pkl into report-ready numbers.

Usage:
  uv run python F_analyze.py D_g05.pkl [--membership PATH_TO_coords.npz]
"""

import argparse
import pickle

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("pkl")
ap.add_argument("--membership", default=None, help="coords .npz for an exact induced-membership dedupe check")
ap.add_argument("--model", default=None)
args = ap.parse_args()

path = args.pkl
with open(path, "rb") as fh:
    d = pickle.load(fh)
tag = path.split("D_")[-1].split(".pkl")[0]
print(f"== {tag}: model={d['model']} ==")
print(f"candidates tau={d['tau_vals']} (gaps {d['gt']}) lam={d['lam_vals']} (gaps {d['gl']})")
print(
    f"family={d['family_size']} trees={d['n_trees']} scored={d['n_scored']} secs={d['secs']:.1f} "
    f"({d['secs'] / max(d['n_scored'], 1):.3f}s/eval)"
)
clean = sorted([r for r in d["results"] if r["n_empty"] == 0], key=lambda r: r["rms"])
print(f"clean={len(clean)} excluded_empty={d['n_scored'] - len(clean)}")
print("top-10 clean:")
for i, r in enumerate(clean[:10]):
    print(f"  {i + 1:2d}. rms={r['rms']:.6e} n_groups={r['n_groups']} rects={r['key']}")

known = d.get("known", {})
print("known trees:")
for name, k in known.items():
    print(f"  {name:16s} in_family={k['in_family']} rms_here={k['rms_here']} rank_clean={k['rank_clean']}")

if clean:
    b = clean[0]["rms"]
    for pct in (0.1, 1.0, 5.0):
        n = sum(1 for r in clean if r["rms"] <= b * (1 + pct / 100))
        print(f"  within {pct:>4}% of best: {n}")
    vals = sorted({round(r["rms"], 1) for r in clean})
    print(f"  distinct rms (0.1 float) values: {len(vals)}")
    for ng in sorted({r["n_groups"] for r in clean}):
        bb = min(r["rms"] for r in clean if r["n_groups"] == ng)
        print(f"  best with n_groups={ng}: {bb:.6e}")

if args.membership:
    coords = np.load(args.membership)
    x, y = coords["x"], coords["y"]
    keep = (x >= 3.0) & (x < 5.0) & (y >= -0.63) & (y < 7.0)
    xs = np.asarray(x)[keep]
    ys = np.asarray(y)[keep]

    def membership_key(root, tw, lw):
        groups = []

        def rec(node, idx):
            if node.get("leaf", False) or "axis" not in node:
                groups.append(tuple(sorted(idx.tolist())))
                return
            at = float(node["at"])
            coord = ys if node["axis"] == "tau" else xs
            go_lo = coord[idx] < at
            rec(node["lo"], idx[go_lo])
            rec(node["hi"], idx[~go_lo])

        rec(root, np.arange(xs.size))
        return tuple(sorted(groups))

    sigs = {}
    for r in d["results"]:
        t = r["tree"]
        k = membership_key(t["root"], t["window_tau"], t["window_lam"])
        sigs.setdefault(k, []).append(r)
    n_multi = sum(1 for v in sigs.values() if len(v) > 1)
    n_extra = sum(len(v) - 1 for v in sigs.values())
    print(
        f"induced-membership dedupe: {len(sigs)} distinct membership partitions among {len(d['results'])} "
        f"rect-set signatures; {n_extra} redundant signatures in {n_multi} groups"
    )
    # best per membership partition
    best_by_mem = sorted(min(rr["rms"] for rr in v) for v in sigs.values())
    print(f"best rms overall={best_by_mem[0]:.6e}; 2nd={best_by_mem[1]:.6e} (membership-level)")
