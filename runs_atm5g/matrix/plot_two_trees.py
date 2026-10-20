"""Side-by-side tau-lambda tiling of the g05 and g06 5-group winners from the 5-group campaign."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TREES = [
    ("trees/atm5g/mean_atmosphere_group_05_s0.json", "g05 winner — own rms $4.90\\times10^{7}$"),
    (
        "trees/atm5g/mean_atmosphere_group_06_s1.json",
        "g06 winner — own rms $3.62\\times10^{7}$; scores $2.95\\times10^{7}$ on g05",
    ),
]


def leaves(node, rect, out):
    if node.get("leaf"):
        out.append(rect)
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "tau":
        leaves(node["lo"], (tlo, at, llo, lhi), out)
        leaves(node["hi"], (at, thi, llo, lhi), out)
    else:
        leaves(node["lo"], (tlo, thi, llo, at), out)
        leaves(node["hi"], (tlo, thi, at, lhi), out)


fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for ax, (path, title) in zip(axes, TREES):
    t = json.load(open(path))
    out = []
    leaves(t["root"], (*t["window_tau"], *t["window_lam"]), out)
    for i, (tlo, thi, llo, lhi) in enumerate(out):
        ax.add_patch(
            Rectangle((tlo, llo), thi - tlo, lhi - llo, facecolor=f"C{i % 10}", alpha=0.35, edgecolor="k", lw=1.2)
        )
        ax.text((tlo + thi) / 2, (llo + lhi) / 2, str(i), ha="center", va="center", fontsize=13)
    root = t["root"]
    if root.get("axis") == "tau":
        ax.axvline(float(root["at"]), color="crimson", ls="--", lw=1.2, alpha=0.8)
        ax.text(
            float(root["at"]) + 0.08,
            4.9,
            f"root $\\tau$={float(root['at']):.2f}" + (" (frozen)" if root.get("frozen") else ""),
            color="crimson",
            fontsize=9,
            va="top",
        )
    ax.set_xlim(*t["window_tau"])
    ax.set_ylim(*t["window_lam"])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$-\log_{10}\tau$")
axes[0].set_ylabel(r"$\log_{10}\lambda\,[\mathrm{\AA}]$")
fig.suptitle("5-group winners: g05 vs g06 (leaf labels = group/band index, DFS pre-order)", fontsize=11)
fig.tight_layout()
fig.savefig("runs_atm5g/matrix/g05_vs_g06_winners.png", dpi=150)
print("wrote runs_atm5g/matrix/g05_vs_g06_winners.png")
