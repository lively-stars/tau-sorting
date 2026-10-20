"""Study C / phase B2: sweep clustering tolerances -> (#clusters, #gaps, exact tree count).

Tree count is the exact number of axis-labeled guillotine trees (with multiplicity) built from
the clustered candidate cuts; it is an UPPER BOUND on the number of distinct partitions, so a
combo with tree_count <= budget is guaranteed to fit the scoring budget.
"""

import os
import subprocess
import sys

TMP = "/private/var/folders/xk/57xcd0g96z3cxhpg_6nml33c0000gp/T/opencode/g05g06_study"
B = os.path.join(TMP, "B_enum.py")

TOLS_TAU = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TOLS_LAM = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]

print(
    f"{'tol_tau':>8} {'tol_lam':>8} {'nc_t':>5} {'nc_l':>5} {'ngap_t':>6} {'ngap_l':>6} {'tree_count':>14}", flush=True
)
for tt in TOLS_TAU:
    for tl in TOLS_LAM:
        r = subprocess.run(
            [sys.executable, B, "--mode", "treecount", "--max-leaves", "5", "--tol-tau", str(tt), "--tol-lam", str(tl)],
            capture_output=True,
            text=True,
            cwd="/Users/cernetic/tau-sorting/tau-sorting",
        )
        out = r.stdout
        if r.returncode != 0:
            print(f"tol_tau={tt} tol_lam={tl} FAILED: {r.stderr[-300:]}", flush=True)
            continue

        def grab(key):
            for line in out.splitlines():
                if key in line:
                    return line
            return ""

        ct = grab("tau clusters").split("->")
        nc_t = ct[1].split()[0] if len(ct) > 1 else "?"
        ng_t = ct[-1].split()[0] if len(ct) > 1 else "?"
        cl = grab("lam clusters").split("->")
        nc_l = cl[1].split()[0] if len(cl) > 1 else "?"
        ng_l = cl[-1].split()[0] if len(cl) > 1 else "?"
        tc = grab("leaves: 1").split(":")[-1].strip().split()[0]  # placeholder overwritten below
        for line in out.splitlines():
            if "trees with <=" in line:
                tc = line.split(":")[-1].strip().split()[0]
                break
        print(f"{tt:>8} {tl:>8} {nc_t:>5} {nc_l:>5} {ng_t:>6} {ng_l:>6} {tc:>14}", flush=True)
