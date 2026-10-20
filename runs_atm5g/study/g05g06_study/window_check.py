"""B-study: reproduce the campaign's headline numbers in its own scoring window (default -5,3)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, ".")

import qrad_core as qc  # noqa: E402

MODEL = "mean_atmosphere_group_05.dat"
OUT = Path("/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study")


def load(name):
    import json

    tr = json.loads(Path(f"trees/atm5g/{name}.json").read_text())

    def clean(n):
        if n.get("leaf") or "axis" not in n:
            return
        n.pop("frozen", None)
        clean(n["lo"])
        clean(n["hi"])

    clean(tr["root"])
    return tr


rows = []
for name in [
    "mean_atmosphere_group_05_s0",
    "mean_atmosphere_group_05_nofreeze",
    "mean_atmosphere_group_05_warmstart",
    "mean_atmosphere_group_06_s0",
]:
    tr = load(name)
    r_def = qc.score_binning(None, None, None, model=MODEL, binning_tree=tr)  # default window (-5,3)
    r_win = qc.score_binning(None, None, None, model=MODEL, binning_tree=tr, window=(-0.63, 7.0))
    rows.append((name, r_def["rms"], r_win["rms"], r_def["n_empty"]))
    print(
        f"{name:38s} default(-5,3)={r_def['rms']:.5e}  full(-0.63,7)={r_win['rms']:.5e}  n_empty={r_def['n_empty']}",
        flush=True,
    )
(OUT / "window_scores.txt").write_text("\n".join(str(r) for r in rows))
