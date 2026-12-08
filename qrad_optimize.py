"""Q_rad-driven binning optimizer.

Searches over the opacity binning to directly MINIMIZE the Q_rad rms residual against
the full-ODF reference — unlike tausort's `optimize_tau_bin_edges`, which maximizes a
proxy (per-group high-segment overlap). As we saw in the webapp, the proxy and the real
target disagree, so this optimizes the metric that actually matters.

Decision variables (chosen scope): the interior tau/lambda cut positions of a guillotine
binnings tree (every grid is a guillotine tree), whose leaf count may grow. The outer
tau/lambda window is held fixed. The atmosphere is selectable via `model` (a validated 1D
model under models/; None -> DEFAULT_MODEL).

The optimizer is **tree-only**: every grouping (an explicit guillotine tree, per-tau-group
lambda edges, or shared tau + split flags) is normalized to a guillotine tree and refined via
a single seed/grow/polish path. `beam_width` is the structural knob: `>= 2` (default 3) runs
a non-greedy beam search over tree topologies (keeps rival tilings alive, tries several split
positions per leaf); `1` falls back to the greedy grow (one midpoint split per round,
committed immediately). Each evaluation is a full RTE solve (~0.35 s via
`qrad_core.score_binning`), so this is a run-and-wait / batch tool, bounded by an
eval + wall-clock budget.

The staged pipeline freezes the top tau cut during the bottom-region scan (a search-cost
decision, not an optimality claim). A final `root-release` phase unfreezes that cut,
sweeps it over +-1 in 0.1 steps and re-polishes, with its own fixed evaluation allowance
(`release_root_evals`, default 80) on top of the search budget.

CLI:  uv run python qrad_optimize.py --help
"""

from __future__ import annotations

import copy
import inspect
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO))

import qrad_core  # noqa: E402
import tausort as ts  # noqa: E402
from tausort import parse_split_lambda  # noqa: E402


def _rss_mb() -> float:
    """Current resident set size in MB (Linux /proc/self/status); falls back to ru_maxrss."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _deep_size_mb(obj, _seen=None) -> float:
    """Approximate deep memory (MB) of a structure of dicts/lists/tuples/sets/scalars/ndarrays.
    Shares (same sub-node referenced by many parents) are counted once via id-dedup."""
    import sys as _sys

    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return 0.0
    _seen.add(oid)
    if isinstance(obj, np.ndarray):
        return obj.nbytes / 1e6
    s = _sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            s += _deep_size_mb(k, _seen) + _deep_size_mb(v, _seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            s += _deep_size_mb(v, _seen)
    return s / 1e6


# --- defaults -------------------------------------------------------------------
MIN_GAP_TAU = 0.15  # min spacing between tau edges [-log10 tau], keeps groups from collapsing
MIN_GAP_LAM = 0.10  # min spacing between lambda edges [log10 A]
EMPTY_PENALTY = 0.75  # multiplicative penalty per empty band (see make_evaluator)
ADJUST_STEPS = (0.10, 0.05, 0.02)


# --- guardrails -----------------------------------------------------------------
def _valid_monotone(edges) -> bool:
    return all(edges[i] < edges[i + 1] for i in range(len(edges) - 1))


def _min_gap_ok(edges, min_gap: float) -> bool:
    return all((edges[i + 1] - edges[i]) >= min_gap - 1e-12 for i in range(len(edges) - 1))


def _check_feasible(edges, min_gap: float, name: str) -> None:
    if not _valid_monotone(edges):
        raise ValueError(f"{name} edges must be strictly increasing, got {edges}")
    span = edges[-1] - edges[0]
    need = (len(edges) - 1) * min_gap
    if span < need - 1e-9:
        raise ValueError(
            f"{len(edges) - 1} {name} groups need span >= {need:.3f} but only {span:.3f} "
            f"available (min_gap={min_gap}); reduce groups or min_gap"
        )


# --- objective ------------------------------------------------------------------
def _accepted_kwargs(score, kw: dict) -> dict:
    """Drop the optional keywords the (possibly injected) score function does not accept.

    `score_fn` is dependency-injected and the tests inject a scorer with a
    4-positional signature; the optional keywords (window, min_opacity_delta,
    smooth_window, n_splits, split_mode, rank_mode) are only forwarded when
    the scorer can take them, so an injected scorer keeps working.
    """
    if not kw:
        return kw
    try:
        params = inspect.signature(score).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins without a signature
        return kw
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kw
    return {k: v for k, v in kw.items() if k in params}


def make_evaluator(
    model,
    *,
    metric="rms",
    metric_blend=0.5,
    empty_penalty=EMPTY_PENALTY,
    score_fn=None,
    on_eval=None,
    window=None,
    min_opacity_delta=None,
    smooth_window=None,
    n_splits=None,
    split_mode=None,
    rank_mode=None,
):
    """Return (evaluate, state). `evaluate(*, binning_tree) -> (cost, raw_dict)`.

    cost = base_metric * (1 + empty_penalty * n_empty). The multiplicative empty-band
    penalty counteracts the fact that an empty band is silently dropped from the Q sum
    (which would otherwise *lower* rms and let the search collapse groups). `model` selects
    the atmosphere passed through to `score_fn`; `window` (log10 tau_Ross (lo,hi)) narrows the
    rms/max_abs scoring range and is forwarded only when set, so an injected `score_fn` keeps
    its 4-positional signature by default. `metric` is rms | maxabs | blend, where blend is
    (1 - metric_blend) * rms + metric_blend * max_abs (same units; 0 = rms, 1 = maxabs).
    `n_splits` (opacity segments per group) is likewise
    forwarded only when set, so an injected `score_fn` without that keyword still works.
    `score_fn` is dependency-injected (defaults to
    qrad_core.score_binning) so the search logic is unit-testable against an analytic objective
    with no ODF. `state["n_evals"]` counts calls. `on_eval(n_evals, cost, raw_dict)` (optional)
    fires after every evaluation — used by the webapp for a live progress ticker.
    """
    if metric not in ("rms", "maxabs", "blend"):
        raise ValueError(f"metric must be rms|maxabs|blend, got {metric!r}")
    if not 0.0 <= float(metric_blend) <= 1.0:
        raise ValueError(f"metric_blend must be in [0, 1], got {metric_blend!r}")
    score = score_fn if score_fn is not None else qrad_core.score_binning
    state = {"n_evals": 0}
    _key = {"rms": "rms", "maxabs": "max_abs"}[metric] if metric != "blend" else None
    _w = float(metric_blend)
    _kw = {} if window is None else {"window": (float(window[0]), float(window[1]))}
    if min_opacity_delta is not None:
        _kw["min_opacity_delta"] = float(min_opacity_delta)
    if smooth_window is not None:
        _kw["smooth_window"] = int(smooth_window)
    if n_splits is not None:
        _kw["n_splits"] = int(n_splits)
    if split_mode is not None:
        _kw["split_mode"] = str(split_mode)
    if rank_mode is not None:
        _kw["rank_mode"] = str(rank_mode)
    _kw = _accepted_kwargs(score, _kw)

    def evaluate(*, binning_tree):
        # Tree-only: the optimizer always calls this with a guillotine tree. The positional
        # (tau, lambda, flags) / lambda_edges_per_tau branches are gone — those groupings are now
        # normalized to a tree before evaluation (see optimize_qrad's seeding shim).
        r = score(None, None, None, model, binning_tree=binning_tree, **_kw)
        if _key is not None:
            base = abs(float(r[_key]))
        else:
            base = (1.0 - _w) * abs(float(r["rms"])) + _w * abs(float(r["max_abs"]))
        cost = base * (1.0 + empty_penalty * int(r.get("n_empty", 0)))
        state["n_evals"] += 1
        if on_eval is not None:
            on_eval(state["n_evals"], cost, r)
        return cost, r

    return evaluate, state


@dataclass
class _Budget:
    max_evals: int
    max_seconds: float
    state: dict
    t0: float
    should_stop: object = None  # optional callable -> True to abort at the next check
    target_rms: float | None = None  # stop once the best RAW rms drops to/below this
    plateau_evals: int = 0  # stop if the best rms hasn't improved over this many evals (0 = off)
    plateau_rel: float = 0.005  # "improvement" = best rms fell by >= this fraction of the reference
    best_rms: float = float("inf")  # running best RAW rms (r["rms"], independent of the metric)
    stop_reason: str = ""  # which condition ended the search (for reporting)
    _pl_ref_rms: float = float("inf")  # plateau reference rms
    _pl_ref_n: int = 0  # eval count at which _pl_ref_rms was last set

    def record(self, rms: float, n: int) -> None:
        """Track the running best rms + plateau reference. Called after every evaluation."""
        if rms < self.best_rms:
            self.best_rms = rms
        # reset the plateau window whenever we see a meaningful (>= plateau_rel) improvement
        if self._pl_ref_rms == float("inf") or (self._pl_ref_rms - rms) >= self.plateau_rel * self._pl_ref_rms:
            self._pl_ref_rms, self._pl_ref_n = rms, n

    def reset_plateau(self, n: int) -> None:
        """Restart the plateau window (e.g. after an accepted grow) so it isn't cut short."""
        self._pl_ref_rms, self._pl_ref_n = self.best_rms, n

    def exhausted(self) -> bool:
        if self.should_stop is not None and self.should_stop():
            self.stop_reason = self.stop_reason or "cancelled"
            return True
        n = self.state["n_evals"]
        if n >= self.max_evals:
            self.stop_reason = "max_evals"
            return True
        if (time.perf_counter() - self.t0) >= self.max_seconds:
            self.stop_reason = "max_seconds"
            return True
        if self.target_rms is not None and self.best_rms <= self.target_rms:
            self.stop_reason = "target_rms"
            return True
        if self.plateau_evals > 0 and self._pl_ref_n > 0 and (n - self._pl_ref_n) >= self.plateau_evals:
            self.stop_reason = "plateau"
            return True
        return False


@dataclass
class _Cfg:
    min_gap_tau: float = MIN_GAP_TAU
    min_gap_lam: float = MIN_GAP_LAM
    adjust_steps: tuple = ADJUST_STEPS
    # Few sweeps per tau visit + many rounds => the expensive tau block yields, so the
    # cheap flags/lambda blocks aren't starved of budget (they interleave each round).
    max_sweeps: int = 2
    max_block_rounds: int = 12
    block_tol: float = 1e-4  # relative improvement to keep iterating blocks


# --- general 2D guillotine tree search ------------------------------------------
# A binning tree is {"window_tau": [tlo,thi], "window_lam": [llo,lhi], "root": <node>},
# node = leaf {"leaf": True} or internal {"axis": "tau"|"lam", "at": float, "lo": .., "hi": ..}.
def _is_leaf(node) -> bool:
    return node.get("leaf", False) or "axis" not in node


def _count_leaves(node) -> int:
    return 1 if _is_leaf(node) else _count_leaves(node["lo"]) + _count_leaves(node["hi"])


def _n_leaves(tree) -> int:
    return _count_leaves(tree["root"])


def _leaf_rects(node, rect):
    """(tlo,thi,llo,lhi) per leaf, lo-before-hi DFS."""
    if _is_leaf(node):
        yield rect
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "tau":
        yield from _leaf_rects(node["lo"], (tlo, at, llo, lhi))
        yield from _leaf_rects(node["hi"], (at, thi, llo, lhi))
    else:
        yield from _leaf_rects(node["lo"], (tlo, thi, llo, at))
        yield from _leaf_rects(node["hi"], (tlo, thi, at, lhi))


def _root_rect(tree):
    wt, wl = tree["window_tau"], tree["window_lam"]
    return (float(wt[0]), float(wt[1]), float(wl[0]), float(wl[1]))


def _tree_feasible(tree, min_gap_tau, min_gap_lam) -> bool:
    """Every leaf rectangle must be non-inverted and respect the per-axis min gap."""
    for tlo, thi, llo, lhi in _leaf_rects(tree["root"], _root_rect(tree)):
        if thi <= tlo or lhi <= llo:
            return False
        if (thi - tlo) < min_gap_tau - 1e-12 or (lhi - llo) < min_gap_lam - 1e-12:
            return False
    return True


def _iter_internal(node, rect):
    """(node_ref, axis_lo, axis_hi) for each internal node (axis span = the range its `at` may move in)."""
    if _is_leaf(node):
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "tau":
        yield (node, tlo, thi)
        yield from _iter_internal(node["lo"], (tlo, at, llo, lhi))
        yield from _iter_internal(node["hi"], (at, thi, llo, lhi))
    else:
        yield (node, llo, lhi)
        yield from _iter_internal(node["lo"], (tlo, thi, llo, at))
        yield from _iter_internal(node["hi"], (tlo, thi, at, lhi))


def _iter_leaves_with_path(node, rect, path=()):
    """(path, rect) per leaf — path is a tuple of 'lo'/'hi' from the root, for in-place grow."""
    if _is_leaf(node):
        yield (path, rect)
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "tau":
        yield from _iter_leaves_with_path(node["lo"], (tlo, at, llo, lhi), (*path, "lo"))
        yield from _iter_leaves_with_path(node["hi"], (at, thi, llo, lhi), (*path, "hi"))
    else:
        yield from _iter_leaves_with_path(node["lo"], (tlo, thi, llo, at), (*path, "lo"))
        yield from _iter_leaves_with_path(node["hi"], (tlo, thi, at, lhi), (*path, "hi"))


def _node_at_path(root, path):
    n = root
    for step in path:
        n = n[step]
    return n


def _round_tree(tree) -> dict:
    """Deep-copy a tree with cut positions rounded to 4 decimals — a tidy wire/return payload."""

    def rec(node):
        if _is_leaf(node):
            return {"leaf": True}
        out = {
            "axis": node["axis"],
            "at": round(float(node["at"]), 4),
            "lo": rec(node["lo"]),
            "hi": rec(node["hi"]),
        }
        if node.get("frozen"):
            out["frozen"] = True
        return out

    return {
        "window_tau": [round(float(v), 4) for v in tree["window_tau"]],
        "window_lam": [round(float(v), 4) for v in tree["window_lam"]],
        "root": rec(tree["root"]),
    }


def _check_tree_node(node, *, min_gap_tau, min_gap_lam, tlo, thi, llo, lhi) -> None:
    """Validate one decoded tree node in place (raises ValueError on any shape violation)."""
    if not isinstance(node, dict):
        raise ValueError("tree node must be an object")
    if node.get("leaf", False) or "axis" not in node:
        if "axis" not in node and not node.get("leaf", False):
            raise ValueError("tree leaf node needs 'leaf': true")
        return
    axis = node.get("axis")
    if axis not in ("tau", "lam"):
        raise ValueError(f"tree node axis must be 'tau'|'lam', got {node.get('axis')!r}")
    if not isinstance(node.get("at"), (int, float)) or not math.isfinite(float(node["at"])):
        raise ValueError(f"tree node 'at' must be a finite number, got {node.get('at')!r}")
    at = float(node["at"])
    if axis == "tau":
        if not (tlo + min_gap_tau - 1e-12 <= at <= thi - min_gap_tau + 1e-12):
            raise ValueError(f"tau cut {at} violates min-gap {min_gap_tau} inside [{tlo}, {thi}]")
        _check_tree_node(
            node.get("lo"), min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, tlo=tlo, thi=at, llo=llo, lhi=lhi
        )
        _check_tree_node(
            node.get("hi"), min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, tlo=at, thi=thi, llo=llo, lhi=lhi
        )
    else:
        if not (llo + min_gap_lam - 1e-12 <= at <= lhi - min_gap_lam + 1e-12):
            raise ValueError(f"lambda cut {at} violates min-gap {min_gap_lam} inside [{llo}, {lhi}]")
        _check_tree_node(
            node.get("lo"), min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, tlo=tlo, thi=thi, llo=llo, lhi=at
        )
        _check_tree_node(
            node.get("hi"), min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, tlo=tlo, thi=thi, llo=at, lhi=lhi
        )


def _round_tree_save(tree) -> dict:
    """Deep-copy a tree with cut positions + windows rounded to 6 decimals (the saved payload)."""

    def rec(node):
        if _is_leaf(node):
            return {"leaf": True}
        out = {"axis": node["axis"], "at": round(float(node["at"]), 6), "lo": rec(node["lo"]), "hi": rec(node["hi"])}
        if node.get("frozen"):
            out["frozen"] = True
        return out

    return {
        "window_tau": [round(float(v), 6) for v in tree["window_tau"]],
        "window_lam": [round(float(v), 6) for v in tree["window_lam"]],
        "root": rec(tree["root"]),
    }


def save_tree(tree, path) -> str:
    """Write a guillotine-tree dict {window_tau, window_lam, root} to `path` as JSON.

    Cut positions + windows are rounded to 6 decimals (well inside the min-gap + polish
    tolerances, so a saved tree scores identically when reloaded). Returns the path str.
    """
    payload = _round_tree_save(tree)
    p = Path(path).expanduser()
    p.write_text(json.dumps(payload, indent=2) + "\n")
    return str(p)


def load_tree(path, *, min_gap_tau=MIN_GAP_TAU, min_gap_lam=MIN_GAP_LAM) -> dict:
    """Read a JSON guillotine-tree dict written by `save_tree` (raises ValueError when the
    file is not valid JSON, misses window_tau/window_lam/root, carries non-finite edges,
    or has an axis/cut outside tau|lam / the min-gap box)."""
    try:
        raw = Path(path).expanduser().read_text()
    except OSError as e:
        raise ValueError(f"cannot read tree file {path}: {e}")
    try:
        tree = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"tree file {path} is not valid JSON: {e}")
    if not isinstance(tree, dict):
        raise ValueError(f"tree file {path} must hold a JSON object with window_tau/window_lam/root")
    for key in ("window_tau", "window_lam", "root"):
        if key not in tree:
            raise ValueError(f"tree file {path} misses key {key!r}")
    for key in ("window_tau", "window_lam"):
        win = tree[key]
        if (
            not isinstance(win, (list, tuple))
            or len(win) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in win)
            or not float(win[0]) < float(win[1])
        ):
            raise ValueError(f"tree file {path}: {key} must be 2 increasing finite numbers, got {win!r}")
    if not isinstance(tree["root"], dict):
        raise ValueError(f"tree file {path}: root must be an object")
    tlo, thi = float(tree["window_tau"][0]), float(tree["window_tau"][1])
    llo, lhi = float(tree["window_lam"][0]), float(tree["window_lam"][1])
    _check_tree_node(tree["root"], min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, tlo=tlo, thi=thi, llo=llo, lhi=lhi)
    if not _tree_feasible(tree, min_gap_tau, min_gap_lam):
        raise ValueError(f"tree file {path}: leaf rectangles violate the min-gap box")
    return tree


def _lam_chain(lam_edges):
    """Right-leaning lambda chain over interior cuts; a bare leaf when there is no split."""
    node = {"leaf": True}
    for c in reversed([float(v) for v in lam_edges[1:-1]]):
        node = {"axis": "lam", "at": c, "lo": {"leaf": True}, "hi": node}
    return node


def _tau_chain(tau_edges):
    """Right-leaning tau chain over interior cuts; a bare leaf when there is no split."""
    node = {"leaf": True}
    for c in reversed([float(v) for v in tau_edges[1:-1]]):
        node = {"axis": "tau", "at": c, "lo": {"leaf": True}, "hi": node}
    return node


def tree_from_splits(tau_window, lam_window, splits, *, min_gap_tau=MIN_GAP_TAU, min_gap_lam=MIN_GAP_LAM) -> dict:
    """Build a guillotine tree from an ordered split list over a bounding box.

    `tau_window`/`lam_window` are the outer [lo, hi] edges (-log10 tau / log10 lambda).
    Each split is {"axis": "tau"|"lam", "tau": float, "lam": float}: the cut runs at the
    point's coordinate on `axis` and spans the single existing leaf (bin) containing the
    point — i.e. it stops at the box or at an earlier cross-axis cut. Splits apply in
    order, so deleting an early split reshapes every later one. Example: box tau [-1, 7]
    x lam [3, 5], tau splits at 0 and 2 (full-height), then {"axis": "lam", "tau": 1.0,
    "lam": 3.5} cuts only the tau-[0, 2] bin at lam 3.5.

    Raises ValueError when a window is degenerate, a point falls outside the box, or a
    cut lands within min-gap of its leaf's border on the cut axis.
    """
    try:
        tlo, thi = (float(tau_window[0]), float(tau_window[1]))
        llo, lhi = (float(lam_window[0]), float(lam_window[1]))
    except (TypeError, IndexError, ValueError):
        raise ValueError(f"tau/lambda windows must each hold 2 edges, got {tau_window!r} / {lam_window!r}")
    if not (tlo < thi):
        raise ValueError(f"tau window must be increasing, got {[tlo, thi]}")
    if not (llo < lhi):
        raise ValueError(f"lambda window must be increasing, got {[llo, lhi]}")

    root: dict = {"leaf": True}

    def _leaf_at(node, rect, tau, lam):
        # Walk to the leaf containing (tau, lam); cut points land in the hi child
        # (the digitize(right=False) convention assign_tree uses).
        while not _is_leaf(node):
            t0, t1, l0, l1 = rect
            at = float(node["at"])
            if node["axis"] == "tau":
                node, rect = (node["lo"], (t0, at, l0, l1)) if tau < at else (node["hi"], (at, t1, l0, l1))
            elif node["axis"] == "lam":
                node, rect = (node["lo"], (t0, t1, l0, at)) if lam < at else (node["hi"], (t0, t1, at, l1))
            else:
                raise ValueError(f"unknown tree axis {node['axis']!r}; expected 'tau' or 'lam'")
        return node, rect

    for i, s in enumerate(splits or []):
        try:
            axis, tau, lam = s["axis"], float(s["tau"]), float(s["lam"])
        except (TypeError, KeyError, ValueError):
            raise ValueError(f"split {i}: need {{axis, tau, lam}}, got {s!r}")
        if axis not in ("tau", "lam"):
            raise ValueError(f"split {i}: axis must be 'tau' or 'lam', got {axis!r}")
        if not (tlo <= tau <= thi and llo <= lam <= lhi):
            raise ValueError(f"split {i}: point (tau={tau}, lam={lam}) falls outside the box")
        leaf, (t0, t1, l0, l1) = _leaf_at(root, (tlo, thi, llo, lhi), tau, lam)
        if axis == "tau":
            pos, lo, hi, mg = tau, t0, t1, min_gap_tau
        else:
            pos, lo, hi, mg = lam, l0, l1, min_gap_lam
        if pos - lo < mg - 1e-12 or hi - pos < mg - 1e-12:
            raise ValueError(f"split {i}: {axis} cut at {pos} is within min_gap ({mg}) of its bin edge [{lo}, {hi}]")
        leaf.clear()
        leaf.update({"axis": axis, "at": pos, "lo": {"leaf": True}, "hi": {"leaf": True}})

    return {"window_tau": [tlo, thi], "window_lam": [llo, lhi], "root": root}


def _resnap(cols, min_gap):
    """Re-seat rounded per-column edges to min-gap in place (endpoints pinned).

    Rounding to 4 decimals can collapse two cuts closer than ~5e-5 apart into a
    non-increasing pair; push each interior cut up to prev + min_gap so the columns
    stay strictly increasing without moving the shared outer window.
    """
    for col in cols:
        for j in range(1, len(col) - 1):
            if col[j] - col[j - 1] < min_gap - 1e-12:
                col[j] = col[j - 1] + min_gap


def tree_from_columns(lambda_edges, tau_edges_per_lambda) -> dict:
    """Convert a lambda-column binning to a guillotine tree (lambda cuts at the root,
    a tau chain per column). Each column carries its OWN tau edges (independent counts
    allowed); all columns share the outer [tlo, thi] tau window. Leaves enumerate in
    lambda-major DFS order (column 0's tau stack first)."""
    lam = [float(e) for e in lambda_edges]
    if len(lam) < 2:
        raise ValueError(f"need >= 2 lambda edges, got {lam}")
    cols = [[float(v) for v in e] for e in tau_edges_per_lambda]
    if len(cols) != len(lam) - 1:
        raise ValueError(f"{len(cols)} tau columns for {len(lam) - 1} lambda cells")
    tlo = cols[0][0]
    thi = cols[0][-1]
    for k, e in enumerate(cols):
        if len(e) < 2:
            raise ValueError(f"column {k}: need >= 2 tau edges, got {e}")
        if any(e[i] >= e[i + 1] for i in range(len(e) - 1)):
            raise ValueError(f"column {k}: tau edges must be strictly increasing, got {e}")
        if e[0] != tlo or e[-1] != thi:
            raise ValueError(f"column {k}: outer tau window {e[0], e[-1]} must match column 0 {[tlo, thi]}")
    if any(lam[i] >= lam[i + 1] for i in range(len(lam) - 1)):
        raise ValueError(f"lambda edges must be strictly increasing, got {lam}")
    chains = [_tau_chain(e) for e in cols]
    node = chains[-1]
    for k in range(len(lam) - 2, 0, -1):  # interior lambda cuts only; lam[0]/lam[-1] are the window
        node = {"axis": "lam", "at": lam[k], "lo": chains[k - 1], "hi": node}
    return {"window_tau": [tlo, thi], "window_lam": [lam[0], lam[-1]], "root": node}


def tree_from_lpt(tau_edges, lambda_edges_per_tau) -> dict:
    """Convert a shared-tau + per-tau-group-lambda binning to an equivalent guillotine tree
    (tau cuts at the root, a lambda chain per band) — same rectangle set AND DFS order as
    build_group_specs_per_tau, so it scores identically."""
    tau = [float(e) for e in tau_edges]
    lmin, lmax = float(lambda_edges_per_tau[0][0]), float(lambda_edges_per_tau[0][-1])
    bands = [_lam_chain(x) for x in lambda_edges_per_tau]
    node = bands[-1]
    for k in range(len(tau) - 2, 0, -1):  # interior tau cuts only (tau[1..n-1]); tau[0]/tau[-1] are the window
        node = {"axis": "tau", "at": tau[k], "lo": bands[k - 1], "hi": node}
    return {"window_tau": [tau[0], tau[-1]], "window_lam": [lmin, lmax], "root": node}


def _tree_position_search(tree, cost_tree, *, cfg, budget, min_gap_tau, min_gap_lam, skip_root=False):
    """Gauss-Seidel coordinate descent on every internal cut's position. Each candidate must
    stay in its node's axis span (per-axis min gap) and keep the whole tree feasible; the best
    strict improvement per node is committed in place. `skip_root` leaves the root cut where
    it is (used by the root-complete branch, where the root position is the branch's identity
    and polishing it before the allocation moves would drag every branch into the same basin).
    """
    best = cost_tree(tree)
    for _ in range(cfg.max_sweeps):
        improved = False
        spans = {id(n): (lo, hi) for n, lo, hi in _iter_internal(tree["root"], _root_rect(tree))}
        for node, _span_lo, _span_hi in list(_iter_internal(tree["root"], _root_rect(tree))):
            if node.get("frozen"):
                continue  # staged seed cut: position fixed, never wiggled again
            if skip_root and node is tree["root"]:
                continue  # root-complete branch: the seed's root position is fixed for now
            mg = min_gap_tau if node["axis"] == "tau" else min_gap_lam
            old = float(node["at"])
            best_at, best_c = old, best
            for step in cfg.adjust_steps:
                for d in (-1.0, +1.0):
                    if budget.exhausted():
                        node["at"] = best_at
                        return tree, best_c
                    cand = old + d * step
                    if cand <= spans[id(node)][0] + mg - 1e-12 or cand >= spans[id(node)][1] - mg + 1e-12:
                        continue
                    node["at"] = cand
                    if not _tree_feasible(tree, min_gap_tau, min_gap_lam):
                        continue
                    c = cost_tree(tree)
                    if c < best_c - 1e-12:
                        best_c, best_at = c, cand
            node["at"] = best_at
            if best_c < best - 1e-12:
                best, improved = best_c, True
        if not improved:
            break
    return tree, best


def _block_fixed_point_tree(tree, cost_tree, *, cfg, budget, min_gap_tau, min_gap_lam, report=None, skip_root=False):
    best = cost_tree(tree)
    for _ in range(cfg.max_block_rounds):
        start = best
        tree, best = _tree_position_search(
            tree,
            cost_tree,
            cfg=cfg,
            budget=budget,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            skip_root=skip_root,
        )
        if report:
            report("tree", best, _n_leaves(tree))
        if budget.exhausted() or (start - best) <= cfg.block_tol * max(abs(start), 1.0):
            break
    return tree, best


def _refine_node(tree, path, cost_tree, *, cfg, budget, min_gap_tau, min_gap_lam, best=None):
    """Coordinate-descend a SINGLE internal node's cut position. Cheap refine used while growing
    (the rest of the tree was already refined, so re-sweeping every node per candidate is wasteful
    and — at RTE cost — eats the whole budget before the tree can grow)."""
    node = _node_at_path(tree["root"], path)
    if node.get("frozen"):
        return tree, best if best is not None else cost_tree(tree)  # staged seed cut: fixed
    spans = {id(n): (lo, hi) for n, lo, hi in _iter_internal(tree["root"], _root_rect(tree))}
    if id(node) not in spans:
        return tree, best if best is not None else cost_tree(tree)
    mg = min_gap_tau if node["axis"] == "tau" else min_gap_lam
    best_c = best if best is not None else cost_tree(tree)
    best_at = float(node["at"])
    for step in cfg.adjust_steps:
        old = best_at
        for d in (-1.0, +1.0):
            if budget.exhausted():
                node["at"] = best_at
                return tree, best_c
            cand = old + d * step
            if cand <= spans[id(node)][0] + mg - 1e-12 or cand >= spans[id(node)][1] - mg + 1e-12:
                continue
            node["at"] = cand
            if not _tree_feasible(tree, min_gap_tau, min_gap_lam):
                continue
            c = cost_tree(tree)
            if c < best_c - 1e-12:
                best_c, best_at = c, cand
    node["at"] = best_at
    return tree, best_c


def _grow_tree(tree, cost_tree, *, cfg, budget, min_gap_tau, min_gap_lam, max_try=6, light=True):
    """Structural grow: among the widest few leaves, split each on tau AND on lambda at its
    midpoint, refine positions, and return the (tree, cost) of the best split found. None if no
    leaf can be split within the min gap. With ``light`` only the new cut is refined (cheap);
    otherwise the whole tree is re-refined (slow, RTE-bound).

    max_try must be wide enough that a lambda sub-cell (half the area of a full-lambda band, so it
    never ranks among the top few widest) is still eligible for a tau sub-split — otherwise a
    general-2D split (tau boundary that differs per lambda region) is never even evaluated."""
    leaves = sorted(
        _iter_leaves_with_path(tree["root"], _root_rect(tree)),
        key=lambda pr: (pr[1][1] - pr[1][0]) * (pr[1][3] - pr[1][2]),
        reverse=True,
    )
    best_tree, best_c = None, float("inf")
    tried = 0
    for path, (tlo, thi, llo, lhi) in leaves:
        if tried >= max_try or budget.exhausted():
            break
        cands = []
        if (thi - tlo) >= 2 * min_gap_tau:
            cands.append(("tau", 0.5 * (tlo + thi)))
        if (lhi - llo) >= 2 * min_gap_lam:
            cands.append(("lam", 0.5 * (llo + lhi)))
        if not cands:
            continue
        tried += 1
        for axis, mid in cands:
            if budget.exhausted():
                break
            cand = copy.deepcopy(tree)
            leaf = _node_at_path(cand["root"], path)
            leaf.clear()
            leaf.update({"axis": axis, "at": mid, "lo": {"leaf": True}, "hi": {"leaf": True}})
            if not _tree_feasible(cand, min_gap_tau, min_gap_lam):
                continue
            if light:
                cand, c = _refine_node(
                    cand, path, cost_tree, cfg=cfg, budget=budget, min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam
                )
            else:
                cand, c = _block_fixed_point_tree(
                    cand, cost_tree, cfg=cfg, budget=budget, min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam
                )
            if c < best_c:
                best_tree, best_c = cand, c
    return (best_tree, best_c) if best_tree is not None else None


def _tree_signature(tree):
    """Canonical signature of a tree's leaf-rectangle set (rounded, sorted). Two tilings
    with the same signature score identically, so beam search can drop duplicates."""
    rects = list(_leaf_rects(tree["root"], _root_rect(tree)))
    return tuple(sorted((round(tlo, 3), round(thi, 3), round(llo, 3), round(lhi, 3)) for tlo, thi, llo, lhi in rects))


# --- canonical coordinates & exact partition signatures -----------------------------
# A cut position enters the score only through the band mask it induces, and the mask is
# piecewise constant in the position: it changes only when the cut crosses a sub-bin
# coordinate (membership) or a Rosseland-level threshold (the bottom layer index of the
# leaf, which sets the within-group opacity ranking). The helpers below turn that
# observation into a finite, canonical set of cut positions and an exact partition key.
def canonical_axis_positions(values, lo, hi, min_gap) -> list[float]:
    """One representative cut position per gap between consecutive distinct coordinates.

    Every cut inside one gap induces the same partition (and therefore the same score),
    so one position per gap covers the axis exhaustively. The representative is the gap
    midpoint; positions that leave less than `min_gap` of room on either side of the
    axis window are dropped (the same guard the tree feasibility check applies).

    Pure: no ODF, no atmosphere -- just the coordinate values.
    """
    vals = sorted({float(v) for v in values if lo <= v <= hi})
    pos = [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
    return [p for p in pos if lo + min_gap + 1e-12 < p < hi - min_gap - 1e-12]


def canonical_tau_positions(inv, *, tau_window, lam_window, min_gap=MIN_GAP_TAU) -> list[float]:
    """Canonical positions for a root tau cut on one atmosphere.

    The breakpoints of the score in a tau cut position are (i) the distinct in-window
    sub-bin tau coordinates (`inv["bin_y_all"]`, the -log10 tau of each sub-bin) and
    (ii) the Rosseland-level thresholds -log10 tau_ross[k] of the atmosphere, because a
    leaf's bottom layer index is a step function of the leaf's lower tau edge. The union
    of the two sets is the canonical breakpoint set; `canonical_axis_positions` turns it
    into one representative position per gap.

    `inv` is the precompute cache of one model (`qrad_core.inv_for`); only the
    atmosphere-independent sub-bin geometry and the model's Rosseland profile are used.
    """
    y = np.asarray(inv["bin_y_all"], dtype=float)
    x = np.asarray(inv["bin_x_all"], dtype=float)
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    in_win = (y >= tlo) & (y < thi) & (x >= llo) & (x < lhi)
    yw = np.unique(y[in_win])
    tau_ross = np.asarray(inv["tau_ross"], dtype=float)
    with np.errstate(divide="ignore"):
        thr = -np.log10(tau_ross)
    thr = thr[np.isfinite(thr)]
    thr_win = thr[(thr > tlo) & (thr < thi)]
    merged = np.unique(np.concatenate((yw, thr_win)))
    return canonical_axis_positions(merged, tlo, thi, min_gap)


def in_window_tau_coords(inv, *, tau_window, lam_window) -> np.ndarray:
    """The distinct in-window sub-bin tau coordinates (-log10 tau) of one atmosphere."""
    y = np.asarray(inv["bin_y_all"], dtype=float)
    x = np.asarray(inv["bin_x_all"], dtype=float)
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    in_win = (y >= tlo) & (y < thi) & (x >= llo) & (x < lhi)
    return np.unique(y[in_win])


def partition_signature(tree, tau_rosseland, wl_centers) -> tuple[int, ...]:
    """Exact signature of the partition a tree induces on the sub-bin grid.

    The tuple is the leaf index of every sub-bin (in the ODF's sub-bin order), relabelled
    by first occurrence, with -1 for the sub-bins outside the tree's lambda window (the tau
    window is open-ended for membership, see `tausort.assign_tree`). Two trees
    with the same signature induce the same partition and therefore score identically.
    Unlike `_tree_signature` (which rounds the rectangle corners to 3 decimals and can
    therefore collide for genuinely different partitions) this key is exact.

    `tau_rosseland` is the sub-bin's Rosseland tau and `wl_centers` its wavelength
    centre -- the same arguments `tausort.assign_tree` takes.
    """
    idx = np.asarray(
        ts.assign_tree(tau_rosseland, wl_centers, tree["root"], tree["window_tau"], tree["window_lam"]),
        dtype=np.int64,
    )
    uniq, first = np.unique(idx, return_index=True)
    inside = uniq >= 0
    if not inside.any():
        return tuple([-1] * int(idx.size))
    order = np.argsort(first[inside], kind="stable")
    rank = np.empty(int(inside.sum()), dtype=np.int64)
    rank[order] = np.arange(rank.size, dtype=np.int64)
    lut = np.full(int(uniq.max()) + 1, -1, dtype=np.int64)
    lut[uniq[inside]] = rank
    out = np.where(idx < 0, -1, lut[np.maximum(idx, 0)])
    return tuple(int(v) for v in out)


def partition_key(signature) -> bytes:
    """Compact, exact, hashable key of a partition signature (lossless byte encoding)."""
    return np.asarray(signature, dtype=np.int16).tobytes()


def partition_signature_for_model(tree, model=None) -> tuple[int, ...]:
    """Exact partition signature of a tree on one atmosphere (`qrad_core.inv_for`)."""
    inv = qrad_core.inv_for(model)
    return partition_signature(tree, inv["tau_at_lam1"], inv["wl_centers"])


def _beam_grow_tree(
    tree,
    cost_tree,
    *,
    cfg,
    budget,
    min_gap_tau,
    min_gap_lam,
    max_groups,
    beam_width=3,
    beam_positions=(0.35, 0.5, 0.65),
    beam_leaves=4,
    grow_tol=0.0,
    explore=0.0,  # early exploration: first `explore_rounds` grow rounds also continue when
    explore_rounds=0,  # the shortfall vs grow_tol stays within this fraction (jump around early)
    report=None,
):
    """Non-greedy beam search over guillotine-tree topologies (``beam_width >= 2``).

    Maintains up to ``beam_width`` candidate trees in parallel. Each round expands every
    survivor by splitting its widest few leaves on tau and/or lambda at several positions
    (not only the midpoint), scores each child at its split position, and keeps the best
    ``beam_width`` *distinct* tilings (deduped by leaf-rectangle signature). Stops when a
    round's best child fails to beat the running best by more than ``grow_tol``, or when the
    leaf cap / budget is hit.

    Unlike greedy ``_grow_tree`` — which tries only midpoint splits and commits the single
    best immediately, pruning every alternative — beam keeps rival topologies alive so an
    unfavourable early split can't lock out a better one. It is a genuine (beam-bounded)
    exploration of the tiling space rather than one greedy trajectory.

    Child positions are scored raw during the search (no per-child refine); the caller's
    final ``_block_fixed_point_tree`` polish optimizes the winner's cut positions. Returns
    the single best ``(tree, cost)`` seen across all rounds.
    """
    best_tree, best_c = copy.deepcopy(tree), cost_tree(tree)
    beam = [(copy.deepcopy(tree), best_c)]
    explore_used = 0
    while _n_leaves(best_tree) < max_groups and not budget.exhausted():
        children = []  # (signature, tree, cost)
        for btree, _bc in beam:
            cands = sorted(
                _iter_leaves_with_path(btree["root"], _root_rect(btree)),
                key=lambda pr: (pr[1][1] - pr[1][0]) * (pr[1][3] - pr[1][2]),
                reverse=True,
            )[:beam_leaves]
            for path, (tlo, thi, llo, lhi) in cands:
                for axis, lo, hi, mg in (("tau", tlo, thi, min_gap_tau), ("lam", llo, lhi, min_gap_lam)):
                    if (hi - lo) < 2 * mg:
                        continue
                    for f in beam_positions:
                        if budget.exhausted():
                            break
                        pos = lo + f * (hi - lo)
                        if pos - lo < mg - 1e-12 or hi - pos < mg - 1e-12:
                            continue
                        cand = copy.deepcopy(btree)
                        leaf = _node_at_path(cand["root"], path)
                        leaf.clear()
                        leaf.update({"axis": axis, "at": pos, "lo": {"leaf": True}, "hi": {"leaf": True}})
                        if not _tree_feasible(cand, min_gap_tau, min_gap_lam):
                            continue
                        children.append((_tree_signature(cand), cand, cost_tree(cand)))
        if not children:
            break
        children.sort(key=lambda t: t[2])
        new_beam, seen = [], set()
        for sig, ct, cc in children:
            if sig in seen:
                continue
            seen.add(sig)
            new_beam.append((ct, cc))
            if len(new_beam) >= beam_width:
                break
        round_best_tree, round_best_c = new_beam[0]
        if report:
            report("beam", round_best_c, _n_leaves(round_best_tree))
        shortfall = best_c - round_best_c
        if shortfall <= 0 and explore_used < explore_rounds:
            # Early exploration (checked BEFORE the grow bar): adopt a non-improving round
            # winner to jump out of the local basin, provided it is within `explore` fraction
            # of the running cost. The leaf cap + budget still bound the walk.
            if (round_best_c - best_c) / max(abs(best_c), 1.0) <= explore:
                explore_used += 1
                best_tree, best_c = copy.deepcopy(round_best_tree), round_best_c
                beam = new_beam
                continue
        if shortfall <= grow_tol:
            break  # this round didn't beat the running best past the threshold -> converged
        best_tree, best_c = copy.deepcopy(round_best_tree), round_best_c
        beam = new_beam
    return best_tree, best_c


def _remove_node_at_path(root, path):
    """Collapse the internal node at `path` into a leaf (its whole subtree merges into one group,
    freeing ``leaves - 1`` slots). Callers must only pass paths yielded by
    `_iter_removable_with_path` (never frozen-covering)."""
    n = _node_at_path(root, path)
    n.clear()
    n["leaf"] = True


def _subtree_guarded(node) -> bool:
    """True when `node` or any descendant carries a frozen flag -- collapsing such a subtree
    would touch the fixed skeleton."""
    if node.get("frozen"):
        return True
    if _is_leaf(node):
        return False
    return _subtree_guarded(node["lo"]) or _subtree_guarded(node["hi"])


def _iter_removable_with_path(node, rect, path=()):
    """Collapsible internal nodes, cheapest first. Collapsing the node at `path` into a leaf frees
    ``_count_leaves(subtree) - 1`` leaf slots. Yields (path, rect, freed): the two-leaf fast path
    (freed == 1) first in DFS order, then nested collapses (freed > 1, ascending). Nodes carrying
    -- or covering -- frozen flags are never yielded."""
    found: list = []

    def walk(n, r, p):
        if _is_leaf(n):
            return
        tlo, thi, llo, lhi = r
        at = float(n["at"])
        if n["axis"] == "tau":
            rlo, rhi = (tlo, at, llo, lhi), (at, thi, llo, lhi)
        else:
            rlo, rhi = (tlo, thi, llo, at), (tlo, thi, at, lhi)
        if not _subtree_guarded(n):
            found.append((_count_leaves(n) - 1, p, r))
        walk(n["lo"], rlo, (*p, "lo"))
        walk(n["hi"], rhi, (*p, "hi"))

    walk(node, rect, path)
    found.sort(key=lambda t: t[0])  # stable: DFS order among equal freed counts
    for freed, p, r in found:
        yield (p, r, freed)


def _iter_lam_columns(node, rect, path=()):
    """(path, rect) per internal lambda node -- each spans a two-column pair (its lo/hi subtrees)."""
    if _is_leaf(node):
        return
    tlo, thi, llo, lhi = rect
    at = float(node["at"])
    if node["axis"] == "lam":
        yield (path, rect)
        rlo, rhi = (tlo, thi, llo, at), (tlo, thi, at, lhi)
    else:
        rlo, rhi = (tlo, at, llo, lhi), (at, thi, llo, lhi)
    yield from _iter_lam_columns(node["lo"], rlo, (*path, "lo"))
    yield from _iter_lam_columns(node["hi"], rhi, (*path, "hi"))


def _try_transplant(base, *, cost_tree, cfg, budget, max_groups, min_gap_tau, min_gap_lam, positions, adopt):
    """Cross-column depth transplant: for each shared lambda cut, collapse a tau cut inside one
    column (freeing `freed` leaf slots, nested collapses included) and cut the other column on tau
    at `positions` fractions. Winners promote through `adopt(cand, new_path, joint_paths)` with the
    shared lambda cut jointly polished, so moves that only pay off once L follows the depth across
    columns survive the cheap pre-filter. First-improvement: True on adoption."""
    n_base = _n_leaves(base)
    for lampath, lamrect in list(_iter_lam_columns(base["root"], _root_rect(base))):
        if budget.exhausted():
            return False
        lamnode = _node_at_path(base["root"], lampath)
        tlo, thi, llo, lhi = lamrect
        lat = float(lamnode["at"])
        cols = (
            (lamnode["lo"], (tlo, thi, llo, lat), (*lampath, "lo")),
            (lamnode["hi"], (tlo, thi, lat, lhi), (*lampath, "hi")),
        )
        for di in (0, 1):
            donor, drect, dpath = cols[di]
            donee, erect, epath = cols[1 - di]
            removals = [
                (rp, freed)
                for rp, _rr, freed in _iter_removable_with_path(donor, drect)
                if _node_at_path(donor, rp).get("axis") == "tau"
            ]
            if not removals:
                continue
            for rmpath_rel, freed in removals:
                if budget.exhausted():
                    return False
                if n_base - freed + 1 > max_groups:
                    continue  # collapse frees `freed` slots, the re-cut spends one
                for leaf_rel, (ltlo, ltthi, _llo, _lhi) in list(_iter_leaves_with_path(donee, erect)):
                    if (ltthi - ltlo) < 2 * min_gap_tau:
                        continue
                    for f in positions:
                        if budget.exhausted():
                            return False
                        pos = ltlo + f * (ltthi - ltlo)
                        if pos - ltlo < min_gap_tau - 1e-12 or ltthi - pos < min_gap_tau - 1e-12:
                            continue
                        cand = copy.deepcopy(base)
                        _remove_node_at_path(cand["root"], (*dpath, *rmpath_rel))
                        leaf = _node_at_path(cand["root"], (*epath, *leaf_rel))
                        leaf.clear()
                        leaf.update({"axis": "tau", "at": pos, "lo": {"leaf": True}, "hi": {"leaf": True}})
                        if not _tree_feasible(cand, min_gap_tau, min_gap_lam):
                            continue
                        if adopt(cand, (*epath, *leaf_rel), (lampath,)):
                            return True
    return False


def _topology_search(tree, cost_tree, *, cfg, budget, max_groups, min_gap_tau, min_gap_lam, report=None):
    """Greedy topology local search with per-candidate position polish.

    The beam/greedy grow scores split candidates at RAW positions, so a lambda cut -- which only
    pays off once the tau structure is in place and the edges are tuned -- is pruned early and
    the search can converge to a tau-only (or lambda-only) basin. This pass escapes it: from the
    converged tree it tries STRUCTURAL moves, each polished to its position optimum before
    scoring:
      * SPLIT: cut any leaf on tau OR lambda (when under the leaf cap);
      * TRANSPLANT: move tau depth across a shared lambda cut -- collapse a tau cut inside one
        column (nested collapses included) and cut the other column on tau, with the shared
        lambda cut jointly polished alongside the new cut (e.g. reach the deep asymmetric basin
        where one column holds the tau stack and the other spans free);
      * REALLOC: drop a collapsible cut (nested collapses free >1 slot) and re-cut a leaf,
        typically on the other axis -- different topology under the same leaf budget (e.g. trade
        a redundant tau-group for a lambda split of the photospheric group).
    Each candidate is cheaply pre-filtered by refining only its new cut (`_refine_node`, plus the
    shared lambda cut for transplants); only promising ones get a full `_block_fixed_point_tree`
    polish. First-improvement greedy, restart after each adoption; bounded by `budget`; never
    increases the cost.
    """
    positions = (0.35, 0.5, 0.65)
    state = {"tree": copy.deepcopy(tree), "c": cost_tree(tree)}

    def adopt_if_better(cand, new_path, joint_paths=()):
        # Cheap pre-filter: refine ONLY the newly added cut (plus joint cuts such as a
        # transplant's shared lambda cut) against the running best.
        cand, c = _refine_node(
            cand,
            new_path,
            cost_tree,
            cfg=cfg,
            budget=budget,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            best=state["c"],
        )
        for jp in joint_paths:
            if budget.exhausted():
                break
            cand, c = _refine_node(
                cand,
                jp,
                cost_tree,
                cfg=cfg,
                budget=budget,
                min_gap_tau=min_gap_tau,
                min_gap_lam=min_gap_lam,
                best=c,
            )
        if c >= state["c"] - 1e-9 or budget.exhausted():
            return False
        # Promising -> full position polish, then adopt if it still wins.
        cand, c = _block_fixed_point_tree(
            cand, cost_tree, cfg=cfg, budget=budget, min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam
        )
        if c < state["c"] - 1e-9:
            state["tree"], state["c"] = cand, c
            if report:
                report("topo", c, _n_leaves(cand))
            return True
        return False

    def try_splits(base):
        """Try splitting every leaf on both axes; adopt on the first improvement. Returns True if any."""
        for path, (tlo, thi, llo, lhi) in list(_iter_leaves_with_path(base["root"], _root_rect(base))):
            if budget.exhausted():
                return False
            for axis, lo, hi, mg in (("tau", tlo, thi, min_gap_tau), ("lam", llo, lhi, min_gap_lam)):
                if (hi - lo) < 2 * mg:
                    continue
                for f in positions:
                    if budget.exhausted():
                        return False
                    pos = lo + f * (hi - lo)
                    if pos - lo < mg - 1e-12 or hi - pos < mg - 1e-12:
                        continue
                    cand = copy.deepcopy(base)
                    leaf = _node_at_path(cand["root"], path)
                    leaf.clear()
                    leaf.update({"axis": axis, "at": pos, "lo": {"leaf": True}, "hi": {"leaf": True}})
                    if not _tree_feasible(cand, min_gap_tau, min_gap_lam):
                        continue
                    if adopt_if_better(cand, path):
                        return True
        return False

    improved = True
    while improved and not budget.exhausted():
        improved = False
        # SPLIT (grow a leaf on either axis) when there is room under the cap.
        if _n_leaves(state["tree"]) < max_groups and try_splits(state["tree"]):
            improved = True
            continue
        # TRANSPLANT (move tau depth across a shared lambda cut, L jointly polished).
        if _try_transplant(
            state["tree"],
            cost_tree=cost_tree,
            cfg=cfg,
            budget=budget,
            max_groups=max_groups,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            positions=positions,
            adopt=adopt_if_better,
        ):
            improved = True
            continue
        # REALLOC: remove each collapsible cut (nested collapses free >1 slot), then re-split.
        for rmpath, _rr, _freed in list(_iter_removable_with_path(state["tree"]["root"], _root_rect(state["tree"]))):
            if budget.exhausted():
                break
            if _node_at_path(state["tree"]["root"], rmpath).get("frozen"):
                continue  # staged seed cut: never remove the fixed skeleton
            base = copy.deepcopy(state["tree"])
            _remove_node_at_path(base["root"], rmpath)  # collapse the subtree -> free its leaf slots
            if try_splits(base):
                improved = True
                break
    return state["tree"], state["c"]


def staged_seed_tree(tau_window, lam_window, n_initial_tau_bins, *, min_gap_tau=MIN_GAP_TAU) -> dict:
    """Seed the staged path: `n_initial_tau_bins` equally-spaced tau groups over the outer
    tau window (full lambda width, no lambda cuts). Raises ValueError below 1 bin or when
    the equal spacing violates `min_gap_tau`."""
    n = int(n_initial_tau_bins)
    # Best τ-only 3-bin split from exhaustive dτ=0.5 enumeration on G2_1D.dat
    # (rms=1.9933e8; runner-up also at 1.87 + second cut at 2.37): narrow photospheric
    # band [1.87, 2.87] instead of uniform spacing.
    _BEST_TAU3 = [1.87, 2.87]
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    if n < 1:
        raise ValueError(f"need >= 1 initial tau bin, got {n_initial_tau_bins!r}")
    if n == 3 and tlo <= _BEST_TAU3[0] and _BEST_TAU3[-1] <= thi:
        cuts = [_BEST_TAU3[0], _BEST_TAU3[1]]  # optimal τ-only 3-bin seed, not uniform
    else:
        step = (thi - tlo) / n
        if step < min_gap_tau - 1e-12:
            raise ValueError(f"{n} initial tau bins over [{tlo}, {thi}] need spacing {min_gap_tau}, got {step}")
        cuts = [round(tlo + step * k, 4) for k in range(1, n)]
    splits = [{"axis": "tau", "tau": t, "lam": 0.5 * (float(lam_window[0]) + float(lam_window[1]))} for t in cuts]
    return tree_from_splits(list(tau_window), list(lam_window), splits, min_gap_tau=min_gap_tau)


def _tau_cuts_sorted(tree) -> list[float]:
    """Sorted interior tau-cut positions of a tau-only tree (DFS collect, then sort)."""
    cuts: list[float] = []

    def walk(node):
        if _is_leaf(node):
            return
        if node.get("axis") == "tau":
            cuts.append(float(node["at"]))
        walk(node["lo"])
        walk(node["hi"])

    walk(tree["root"])
    return sorted(cuts)


def _grid_points(lo, hi, d):
    """Grid lo..hi inclusive at step d, with hi forced as the last point."""
    n = int(round((hi - lo) / d)) + 1
    pts = [lo + i * d for i in range(n)]
    pts[-1] = hi
    return pts


def _tau_only_tree(tau_window, lam_window, cuts) -> dict:
    """Tau-only guillotine tree (full lambda width) over `cuts` — the scan's candidate shape."""
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    return {
        "window_tau": [tlo, thi],
        "window_lam": [llo, lhi],
        "root": _tau_chain([tlo, *sorted(float(c) for c in cuts), thi]),
    }


def scan_tau_seeds(
    n,
    tau_window,
    lam_window,
    n_bins,
    *,
    min_gap_tau=MIN_GAP_TAU,
    min_gap_lam=MIN_GAP_LAM,
    dtau=0.5,
    n_keep=5,
    cost_tree,
    budget=None,
    rng=None,
) -> list:
    """Latin-hypercube seed scan over tau-cut sets.

    LHS-samples `n` cut sets (`n_bins - 1` cuts each) on the `dtau` grid over `tau_window`,
    scores each raw via `cost_tree` on a tau-only tree (full lambda width), keeps the best
    `n_keep` pairwise-separated by >= `min_gap_tau` in every cut (greedy: sort by cost, take
    if separated from all taken), light-polishes each kept seed with a single-round
    `_block_fixed_point_tree` (the winner is fully polished downstream), and returns
    [(cost, tree)] best-first. Scoring is fully via the injected `cost_tree`, so this is
    data-free testable with an analytic objective.
    """
    n, n_bins, n_keep = int(n), int(n_bins), int(n_keep)
    if n <= 0 or n_keep <= 0:
        return []
    if n_bins < 1:
        raise ValueError(f"need >= 1 tau bin, got {n_bins!r}")
    if cost_tree is None:
        raise ValueError("scan_tau_seeds needs cost_tree(tree) -> cost")
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    if not thi > tlo:
        raise ValueError(f"tau window must be increasing, got {[tlo, thi]}")
    k = n_bins - 1
    grid = _grid_points(tlo, thi, float(dtau))[1:-1]  # interior dtau points; endpoints never move
    if k > 0 and not grid:
        return []
    gen = np.random.default_rng(rng)
    mg = float(min_gap_tau)

    def _feasible(cuts) -> bool:
        span = [tlo, *cuts, thi]
        return all(b > a and b - a >= mg - 1e-12 for a, b in zip(span, span[1:]))

    seen: set[tuple] = set()
    scored: list[tuple[float, tuple, dict]] = []
    for _ in range(25):
        if len(seen) >= n or (budget is not None and budget.exhausted()):
            break
        strata = np.empty((n, k))
        for j in range(k):
            strata[:, j] = (gen.permutation(n) + gen.random(n)) / n
        for i in range(n):
            if len(seen) >= n:
                break
            snapped = (
                sorted(min(grid, key=lambda g, s=s: abs(g - (tlo + s * (thi - tlo)))) for s in strata[i]) if k else []
            )
            key = tuple(snapped)
            if key in seen or not _feasible(snapped):
                continue
            seen.add(key)
            tree = _tau_only_tree([tlo, thi], lam_window, snapped)
            scored.append((float(cost_tree(tree)), key, tree))
    scored.sort(key=lambda s: s[0])
    kept = []
    for cost, key, tree in scored:
        if len(kept) >= n_keep:
            break
        if k and any(min(abs(a - b) for a, b in zip(key, other)) < mg - 1e-9 for _, other, _ in kept):
            continue
        kept.append((cost, key, tree))
    tight = _Cfg(min_gap_tau=mg, min_gap_lam=min_gap_lam, max_sweeps=1, max_block_rounds=1)
    use_budget = (
        budget
        if budget is not None
        else _Budget(max_evals=10**9, max_seconds=3600.0, state={"n_evals": 0}, t0=time.perf_counter())
    )
    polished = []
    for cost, _key, tree in kept:
        t = copy.deepcopy(tree)
        t, c = _block_fixed_point_tree(
            t, cost_tree, cfg=tight, budget=use_budget, min_gap_tau=mg, min_gap_lam=min_gap_lam
        )
        polished.append((c, t))
    polished.sort(key=lambda s: s[0])
    final = []
    for c, t in polished:
        a = _tau_cuts_sorted(t)
        if k and any(min(abs(x - y) for x, y in zip(a, _tau_cuts_sorted(u))) < mg - 1e-9 for _, u in final):
            continue  # polish nudged two seeds together; keep the cheaper one
        final.append((c, t))
    return final


def _bottom_alloc_tree(tau_window, lam_window, t_top, lam_at, lo_cuts, hi_cuts) -> dict:
    """Flipped bottom-region tree with a per-column tau-depth allocation: root tau@`t_top`
    (deep leaf spans the full lambda width), photospheric region lam@`lam_at` with the
    low-lambda column carrying `lo_cuts` tau cuts and the high-lambda column `hi_cuts` (both
    right-leaning tau chains). 3 + |lo_cuts| + |hi_cuts| leaves. Explicit nested dict (no
    point location); the caller checks `_tree_feasible`."""
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    lo_cuts = sorted(float(c) for c in lo_cuts)
    hi_cuts = sorted(float(c) for c in hi_cuts)
    return {
        "window_tau": [tlo, thi],
        "window_lam": [llo, lhi],
        "root": {
            "axis": "tau",
            "at": float(t_top),
            "lo": {
                "axis": "lam",
                "at": float(lam_at),
                "lo": _tau_chain([tlo, *lo_cuts, float(t_top)]),
                "hi": _tau_chain([tlo, *hi_cuts, float(t_top)]),
            },
            "hi": {"leaf": True},
        },
    }


def _bottom_alloc(tree) -> tuple:
    """(L, lo_cuts, hi_cuts) of a `_bottom_alloc_tree` tiling (sorted tau cuts per column)."""
    bot = tree["root"]["lo"]
    L = float(bot["at"])

    def col_cuts(node):
        cuts = []
        while not _is_leaf(node):
            cuts.append(float(node["at"]))
            node = node["hi"]  # right-leaning chain descends along `hi`
        return tuple(sorted(cuts))

    return (L, col_cuts(bot["lo"]), col_cuts(bot["hi"]))


def scan_bottom_fine_grid(
    tau_window,
    lam_window,
    t_top,
    *,
    min_gap_tau=MIN_GAP_TAU,
    min_gap_lam=MIN_GAP_LAM,
    lam_lo=3.5,
    lam_hi=4.0,
    tau_lo=0.4,
    tau_hi=2.2,
    dlam=0.1,
    dtau=0.2,
    n_keep=3,
    allocations=((2, 0), (0, 2)),
    max_candidates=600,
    cost_tree,
    budget=None,
    freeze_top=True,  # freeze the top cut during survivor polish (False: polish may move it)
) -> list:
    """Deterministic fine-grid scan over flipped bottom-region tilings with a per-column tau-depth allocation.

    Exhaustively enumerates (L, per-column tau-cut combinations) on `_grid_points` over a
    photospheric region (`lam_lo..lam_hi` x `tau_lo..tau_hi`, clamped to the windows): the
    winner's (lambda, tau1, tau2) well is ~0.1% of the joint space, so the grid enumerates it
    instead of sampling it, landing a point within half a step of the well by construction.
    Each candidate is built via `_bottom_alloc_tree`, skipped when `_tree_feasible` fails,
    scored raw via `cost_tree`, then the best `n_keep` OR-separated survivors are light-polished with a
    single-round `_block_fixed_point_tree` (top cut frozen unless `freeze_top=False`) and returned best-first. Cuts within
    a column must be >= `min_gap_tau` apart and inside [tlo, t_top]. At the default spacing the
    full enumeration is 6 x C(10, 2) = 270 candidates per asymmetric allocation (540 raw evals);
    when an allocation's combinatorics exceed `max_candidates // len(allocations)`, a deterministic
    stride subsample keeps the raw-eval budget bounded (no RNG anywhere). Scoring is fully via the
    injected `cost_tree`, so this is data-free testable with an analytic objective.
    """
    n_keep = int(n_keep)
    if n_keep <= 0 or not allocations:
        return []
    if cost_tree is None:
        raise ValueError("scan_bottom_fine_grid needs cost_tree(tree) -> cost")
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    t_top = float(t_top)
    mg_tau, mg_lam = float(min_gap_tau), float(min_gap_lam)
    if (t_top - tlo) < mg_tau - 1e-12 or (thi - t_top) < mg_tau - 1e-12:
        return []  # top cut itself infeasible
    lam_grid = [
        g
        for g in _grid_points(float(lam_lo), float(lam_hi), float(dlam))
        if llo + mg_lam - 1e-12 <= g <= lhi - mg_lam + 1e-12
    ]
    tau_grid = [
        g
        for g in _grid_points(float(tau_lo), float(tau_hi), float(dtau))
        if tlo + mg_tau - 1e-12 <= g <= t_top - mg_tau + 1e-12
    ]
    if not lam_grid or not tau_grid:
        return []

    def _feasible(L, lo, hi) -> bool:
        if L - llo < mg_lam - 1e-12 or lhi - L < mg_lam - 1e-12:
            return False
        for cuts in (lo, hi):
            prev = tlo
            for c in cuts:
                if c - prev < mg_tau - 1e-12:
                    return False
                prev = c
            if t_top - prev < mg_tau - 1e-12:
                return False
        return True

    per_alloc_cap = max(1, int(max_candidates) // max(1, len(list(allocations))))
    scored: list[tuple[float, tuple, tuple, dict]] = []  # (cost, (L, lo, hi), alloc, tree)

    for alloc in allocations:
        n_lo, n_hi = int(alloc[0]), int(alloc[1])
        if n_lo < 0 or n_hi < 0:
            continue
        if n_lo > len(tau_grid) or n_hi > len(tau_grid):
            continue
        n_combo = len(lam_grid) * math.comb(len(tau_grid), n_lo) * math.comb(len(tau_grid), n_hi)
        step = max(1, math.ceil(n_combo / per_alloc_cap))
        idx = 0
        for L in lam_grid:
            for lo in itertools.combinations(tau_grid, n_lo):
                for hi in itertools.combinations(tau_grid, n_hi):
                    idx += 1
                    if (idx - 1) % step != 0:
                        continue  # deterministic stride subsample over the budget cap
                    if budget is not None and budget.exhausted():
                        break
                    if not _feasible(L, lo, hi):
                        continue
                    tree = _bottom_alloc_tree([tlo, thi], [llo, lhi], t_top, L, lo, hi)
                    if not _tree_feasible(tree, mg_tau, mg_lam):
                        continue
                    scored.append((float(cost_tree(tree)), (L, lo, hi), (n_lo, n_hi), tree))
                if budget is not None and budget.exhausted():
                    break
            if budget is not None and budget.exhausted():
                break

    scored.sort(key=lambda s: s[0])

    def _clash(a, b):
        # (L, lo_cuts, hi_cuts, allocation) tuples; different cut-count shapes never clash.
        L1, lo1, hi1, alloc1 = a
        L2, lo2, hi2, alloc2 = b
        if alloc1 != alloc2:
            return False
        return (
            abs(L1 - L2) < mg_lam - 1e-9
            and all(abs(x - y) < mg_tau - 1e-9 for x, y in zip(lo1, lo2))
            and all(abs(x - y) < mg_tau - 1e-9 for x, y in zip(hi1, hi2))
        )

    kept = []
    for cost, (L, lo, hi), (n_lo, n_hi), tree in scored:
        if len(kept) >= n_keep:
            break
        if any(_clash((L, lo, hi, (n_lo, n_hi)), (L2, lo2, hi2, a2)) for _c2, (L2, lo2, hi2), a2, _t2 in kept):
            continue
        kept.append((cost, (L, lo, hi), (n_lo, n_hi), tree))

    tight = _Cfg(min_gap_tau=mg_tau, min_gap_lam=mg_lam, max_sweeps=1, max_block_rounds=1)
    use_budget = (
        budget
        if budget is not None
        else _Budget(max_evals=10**9, max_seconds=3600.0, state={"n_evals": 0}, t0=time.perf_counter())
    )
    polished = []
    for _cost, _alloc, _shape, tree in kept:
        t = copy.deepcopy(tree)
        if freeze_top:
            freeze_tau_cuts(t, top_only=True)  # top cut frozen: the bottom scan never moves it
        t, c = _block_fixed_point_tree(
            t, cost_tree, cfg=tight, budget=use_budget, min_gap_tau=mg_tau, min_gap_lam=mg_lam
        )
        polished.append((c, t))
    polished.sort(key=lambda s: s[0])
    final = []
    for c, t in polished:
        L, lo, hi = _bottom_alloc(t)
        cur = (L, lo, hi, (len(lo), len(hi)))
        clash = False
        for _c2, t2 in final:
            L2, lo2, hi2 = _bottom_alloc(t2)
            if _clash(cur, (L2, lo2, hi2, (len(lo2), len(hi2)))):
                clash = True  # polish nudged two seeds together; keep the cheaper one
                break
        if not clash:
            final.append((c, t))
    return final


def freeze_tau_cuts(tree, *, top_only=True) -> dict:
    """Mark staged seed tau cuts `frozen`: their positions are fixed and later grow/polish/
    topology phases must neither move nor remove them. With `top_only` (default) only the
    top seed cut (highest `at`, the top bin's lower boundary) freezes. New cuts from grow
    stay unfrozen.
    Idempotent."""
    tau_nodes = [node for node, _lo, _hi in _iter_internal(tree["root"], _root_rect(tree)) if node.get("axis") == "tau"]
    if top_only:
        tau_nodes = [max(tau_nodes, key=lambda n: float(n["at"]))] if tau_nodes else []
    for node in tau_nodes:
        node["frozen"] = True
    return tree


def _tau_paths(node, path=()):
    """(path, node) for every internal tau node, root first (pre-order)."""
    if _is_leaf(node):
        return
    if node.get("axis") == "tau":
        yield path, node
    yield from _tau_paths(node["lo"], (*path, "lo"))
    yield from _tau_paths(node["hi"], (*path, "hi"))


def _staged_tau_path(tree) -> tuple | None:
    """Path of the shallowest tau cut (the staged/root cut), or None if the tree has none.

    The cut cannot be found by taking the largest `at`: grow/topo may later add cuts deeper in
    the atmosphere (larger `at`) than the staged one, and `freeze_tau_cuts` itself then marks
    that deeper cut. The shallowest tau node is the structural top of the tree and the one the
    staging freezes in intent."""
    paths = list(_tau_paths(tree["root"]))
    if not paths:
        return None
    return min(paths, key=lambda pn: len(pn[0]))[0]


def release_root_cut(tree) -> tuple | None:
    """Unfreeze the staged tau cut and return its path (None if the tree has no tau cut).

    The staged pipeline freezes the root tau cut for the expensive bottom-region scan, where a
    movable root would multiply the candidate grid. That freeze is a search-cost decision, not a
    statement that the root is optimal: on already-final trees a 1-D sweep of only the staged cut
    improves most tracked winners. The final `root-release` phase unfreezes it and re-polishes so
    the returned tree is positioned optimally in the coordinate staging could not revisit.
    Clears every stale `frozen` flag so the final polish is unconstrained. Idempotent."""
    path = _staged_tau_path(tree)
    if path is None:
        return None
    for _path, node in _tau_paths(tree["root"]):
        node.pop("frozen", None)
    return path


def _release_root_scan(
    tree,
    path,
    cost_tree,
    *,
    cfg,
    budget,
    min_gap_tau,
    min_gap_lam,
    best=None,
    span=(-1.0, 1.0),
    step=0.10,
    report=None,
):
    """Scan the staged tau cut over `span` around its current position, then polish the winner.

    A coordinate descent from the frozen position is not enough: the staged freeze can sit on
    the far side of a local barrier (the s0 tree's frozen 4.87 is separated from the 4.47
    optimum by a rise at 4.9), so `_refine_node`'s +-0.1 steps never leave the basin. The cut
    is a single scalar and the scan is cheap (~21 evals), so enumerate it, then polish. Every
    candidate must pass `_tree_feasible`, so the release cannot create a band narrower than
    the per-axis min gap.
    """
    node = _node_at_path(tree["root"], path)
    spans = {id(n): (lo, hi) for n, lo, hi in _iter_internal(tree["root"], _root_rect(tree))}
    lo, hi = spans.get(id(node), _root_rect(tree)[:2])
    mg = float(min_gap_tau)
    at0 = float(node["at"])

    best_tree, best_c = tree, best if best is not None else cost_tree(tree)
    n_steps = int(round((span[1] - span[0]) / step))
    # Visit positions nearest the current cut first, then work outward on both sides: if the
    # allowance runs out, the most likely optimum is already covered.
    offsets = sorted(
        (round(span[0] + k * step, 4) for k in range(n_steps + 1)),
        key=abs,
    )
    for d in offsets:
        if budget.exhausted():
            break
        at = round(at0 + d, 4)
        if at <= lo + mg - 1e-12 or at >= hi - mg + 1e-12:
            continue
        cand = copy.deepcopy(tree)
        _node_at_path(cand["root"], path)["at"] = at
        if not _tree_feasible(cand, min_gap_tau, min_gap_lam):
            continue
        c = cost_tree(cand)
        if report:
            report("root-scan", c, _n_leaves(cand))
        if c < best_c - 1e-12:
            best_tree, best_c = cand, c

    best_tree, best_c = _refine_node(
        best_tree,
        path,
        cost_tree,
        cfg=cfg,
        budget=budget,
        min_gap_tau=min_gap_tau,
        min_gap_lam=min_gap_lam,
        best=best_c,
    )
    return best_tree, best_c


# --- root-complete staging ----------------------------------------------------------
def root_tau_branch_seed(position, tau_window, lam_window) -> dict | None:
    """Seed tree of one root-complete branch: the root is a tau cut at `position`.

    Two leaves (the root's two children); the branch pipeline then adds the allocation
    structure (lambda column, depth stack) with the beam grow and the topology search.
    Returns None when the cut is not a legal root position of the window.
    """
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    p = float(position)
    if not (tlo < p < thi):
        return None
    return {
        "window_tau": [tlo, thi],
        "window_lam": [llo, lhi],
        "root": {"axis": "tau", "at": p, "lo": {"leaf": True}, "hi": {"leaf": True}},
    }


def _root_branch_search(
    seed_tree,
    cost_tree,
    *,
    cfg,
    budget,
    min_gap_tau,
    min_gap_lam,
    max_groups,
    beam_width,
    beam_positions,
    beam_leaves,
    grow_tol,
    explore,
    explore_rounds,
    alloc="grid",
    alloc_mirror=False,
    alloc_lam_lo=3.5,
    alloc_lam_hi=4.0,
    alloc_dlam=0.1,
    alloc_tau_lo=0.4,
    alloc_tau_hi=2.2,
    alloc_dtau=0.2,
    report=None,
):
    """One root-complete branch: allocation search -> polish -> topology -> polish.

    The root cut is **not** frozen inside a branch (no `frozen` flag is ever set), so the
    position polish may move it and the topology search may split or transplant it away.
    The allocation moves are what let a branch reach a different *allocation* of the
    tau/lambda plane and not merely a different root position -- a root-position sweep
    alone cannot leave the basin (see the study notes in
    runs_atm5g/study/g05g06_study/).

    Two allocation steps are available:

    * ``alloc="grid"`` (default): the staged path's bottom-region fine grid, re-rooted at
      the branch's root cut. It enumerates the (lambda cut, per-column tau cuts) well of
      the photospheric region exhaustively on a coarse grid, which is the allocation the
      campaign's winners are built from. Rooted at every canonical root position, it is
      the "root-complete" version of the staged allocation search.
    * ``alloc="beam"``: the generic beam grow. It is the move repertoire the study calls
      "allocation-capable", but measured on g05 it does *not* reach the winning
      allocation (its raw split positions are too coarse for the sharp lambda well), so it
      is kept as the control arm of the ablation, not as the default.

    The *first* polish deliberately leaves the root alone: the branch's root position is
    its identity, and polishing the bare two-leaf seed would drag every branch to the
    optimum of the single root-cut landscape -- one basin again, which is exactly the
    staging blind spot this phase exists to remove. The root is free to move from the
    post-allocation polish onwards (and only if that improves the structured tree).
    """
    tree = copy.deepcopy(seed_tree)
    best = cost_tree(tree)
    tlo, thi = float(seed_tree["window_tau"][0]), float(seed_tree["window_tau"][1])
    llo, lhi = float(seed_tree["window_lam"][0]), float(seed_tree["window_lam"][1])

    if alloc in ("grid", "both"):
        n_cuts = max(1, int(max_groups) - 3)
        allocations = ((n_cuts, 0), (0, n_cuts)) if alloc_mirror else ((n_cuts, 0),)
        seeds = scan_bottom_fine_grid(
            [tlo, thi],
            [llo, lhi],
            _root_tau_cut(tree) if _root_tau_cut(tree) is not None else 0.5 * (tlo + thi),
            lam_lo=alloc_lam_lo,
            lam_hi=alloc_lam_hi,
            dlam=alloc_dlam,
            tau_lo=alloc_tau_lo,
            tau_hi=alloc_tau_hi,
            dtau=alloc_dtau,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            n_keep=3,
            allocations=allocations,
            cost_tree=cost_tree,
            budget=budget,
            freeze_top=False,  # the root is not frozen: the branch may move it
        )
        for c, cand in seeds:  # best-first
            if c < best:
                tree, best = cand, c
    if alloc in ("beam", "both"):
        if beam_width >= 2:
            tree, best = _beam_grow_tree(
                tree,
                cost_tree,
                cfg=cfg,
                budget=budget,
                min_gap_tau=min_gap_tau,
                min_gap_lam=min_gap_lam,
                max_groups=max_groups,
                beam_width=beam_width,
                beam_positions=tuple(beam_positions),
                beam_leaves=beam_leaves,
                grow_tol=grow_tol,
                explore=explore,
                explore_rounds=explore_rounds,
                report=report,
            )
        else:
            while _n_leaves(tree) < max_groups and not budget.exhausted():
                cand = _grow_tree(
                    tree,
                    cost_tree,
                    cfg=cfg,
                    budget=budget,
                    min_gap_tau=min_gap_tau,
                    min_gap_lam=min_gap_lam,
                    light=True,
                )
                if cand is None:
                    break
                ctree, cbest = cand
                if (best - cbest) > grow_tol:
                    tree, best = ctree, cbest
                else:
                    break
    tree, best = _block_fixed_point_tree(
        tree, cost_tree, cfg=cfg, budget=budget, min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, report=report
    )
    tree, best = _topology_search(
        tree,
        cost_tree,
        cfg=cfg,
        budget=budget,
        max_groups=max_groups,
        min_gap_tau=min_gap_tau,
        min_gap_lam=min_gap_lam,
        report=report,
    )
    tree, best = _block_fixed_point_tree(
        tree, cost_tree, cfg=cfg, budget=budget, min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, report=report
    )
    return tree, best


def root_complete_search(
    positions,
    *,
    tau_window,
    lam_window,
    cost_tree,
    evaluate,
    cfg,
    budget,
    state,
    min_gap_tau=MIN_GAP_TAU,
    min_gap_lam=MIN_GAP_LAM,
    max_groups=8,
    branch_evals=150,
    max_branches=0,
    beam_width=3,
    beam_positions=(0.35, 0.5, 0.65),
    beam_leaves=4,
    grow_tol=None,
    grow_tol_rel=0.01,
    explore=0.0,
    explore_rounds=0,
    alloc="grid",
    alloc_mirror=False,
    alloc_lam_lo=3.5,
    alloc_lam_hi=4.0,
    alloc_dlam=0.1,
    alloc_tau_lo=0.4,
    alloc_tau_hi=2.2,
    alloc_dtau=0.2,
    in_window_tau=None,
    signature_key=None,
    on_branch=None,
    on_progress=None,
    checkpoint=None,
):
    """Root-complete staging: seed the search from *every* canonical root tau cut.

    The staged path freezes its root tau cut, so a basin that needs a different root is
    unreachable from the staged seed. This phase removes that blind spot: every canonical
    root position becomes a branch seed, and a reduced but allocation-capable pipeline
    runs inside each branch with the root never frozen (the staged allocation grid ->
    position polish -> topology search -> position polish; the grid can be swapped for the
    generic beam grow with `alloc="beam"`). The global best over the branches is returned.

    `signature_key(tree) -> hashable` is used to count the *distinct partitions* that were
    evaluated; it must be exact (see `partition_key`). `in_window_tau` (the distinct
    in-window sub-bin tau coordinates) lets the phase drop the root positions whose cut
    would leave one child empty.

    Returns (best_tree, best_cost, coverage) where `coverage` is the machine-readable
    scope report of the phase.
    """
    tlo, thi = float(tau_window[0]), float(tau_window[1])
    llo, lhi = float(lam_window[0]), float(lam_window[1])
    all_positions = [float(p) for p in positions]

    skipped = {"infeasible": 0, "empty_child": 0, "max_branches": 0, "budget": 0}
    seeds: list[tuple[float, dict]] = []
    for p in all_positions:
        tree = root_tau_branch_seed(p, (tlo, thi), (llo, lhi))
        if tree is None or not _tree_feasible(tree, min_gap_tau, min_gap_lam):
            skipped["infeasible"] += 1
            continue
        if in_window_tau is not None:
            coords = np.asarray(in_window_tau, dtype=float)
            i = int(np.searchsorted(coords, p, side="left"))
            if i == 0 or i >= coords.size:  # one child would hold no sub-bin at all
                skipped["empty_child"] += 1
                continue
        if max_branches and len(seeds) >= int(max_branches):
            skipped["max_branches"] += 1
            continue
        seeds.append((p, tree))

    seen_partitions: set[bytes] = set()
    n_evals_start = int(state["n_evals"])

    def _counting_cost(t):
        c = cost_tree(t)
        if signature_key is not None:
            seen_partitions.add(signature_key(t))
        return c

    best_tree, best_c = None, float("inf")
    best_raw = None
    branch_rows: list[dict] = []
    branch_budget_total = int(branch_evals) * len(seeds)
    for idx, (p, seed) in enumerate(seeds):
        if budget.exhausted():
            skipped["budget"] += len(seeds) - idx
            break
        n0 = int(state["n_evals"])
        # The seed is the bare root cut (two leaves): its rms is the root-position landscape
        # of this atmosphere, and the "before" number of the branch.
        seed_rms = float(evaluate(binning_tree=seed)[1]["rms"])
        bb = _Budget(
            max_evals=min(n0 + int(branch_evals), budget.max_evals),
            max_seconds=budget.max_seconds,
            state=state,
            t0=budget.t0,
            should_stop=budget.should_stop,
        )
        # The branch's grow bar is absolute (0 by default): a branch is a short local
        # search around one seed, and any strict improvement counts. The main path's
        # relative bar (`grow_tol_rel`) needs a running-best reference that a per-branch
        # budget does not carry, so the branch uses the absolute one.
        gtol = grow_tol if grow_tol is not None else 0.0
        if not np.isfinite(gtol):
            gtol = 0.0
        tree, c = _root_branch_search(
            seed,
            _counting_cost,
            cfg=cfg,
            budget=bb,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            max_groups=max_groups,
            beam_width=beam_width,
            beam_positions=beam_positions,
            beam_leaves=beam_leaves,
            grow_tol=gtol,
            explore=explore,
            explore_rounds=explore_rounds,
            alloc=alloc,
            alloc_mirror=alloc_mirror,
            alloc_lam_lo=alloc_lam_lo,
            alloc_lam_hi=alloc_lam_hi,
            alloc_dlam=alloc_dlam,
            alloc_tau_lo=alloc_tau_lo,
            alloc_tau_hi=alloc_tau_hi,
            alloc_dtau=alloc_dtau,
            report=(lambda tag, cost, groups: on_progress(tag, cost, groups, state["n_evals"]))
            if on_progress
            else None,
        )
        used = int(state["n_evals"]) - n0
        raw = evaluate(binning_tree=tree)[1]
        row = {
            "index": idx,
            "root_tau_seed": p,
            "seed_rms": seed_rms,
            "rms": float(raw["rms"]),
            "cost": float(c),
            "n_evals": used,
            "n_leaves": _n_leaves(tree),
            "root_tau_final": _root_tau_cut(tree),
        }
        branch_rows.append(row)
        if on_branch is not None:
            on_branch(row)
        if checkpoint is not None:
            checkpoint("root-branch", raw)
        if c < best_c:
            best_c, best_tree, best_raw = c, tree, raw

    if best_tree is None:  # no branch ran (all positions skipped) -> fall back to a bare root cut
        p = all_positions[0] if all_positions else 0.5 * (tlo + thi)
        best_tree = root_tau_branch_seed(p, (tlo, thi), (llo, lhi)) or {
            "window_tau": [tlo, thi],
            "window_lam": [llo, lhi],
            "root": {"leaf": True},
        }
        best_c = cost_tree(best_tree)
        best_raw = evaluate(binning_tree=best_tree)[1]

    rms_values = sorted(float(r["rms"]) for r in branch_rows)
    seed_values = sorted(float(r["seed_rms"]) for r in branch_rows)
    n_evals_total = int(state["n_evals"]) - n_evals_start

    def _q(vals, q):
        if not vals:
            return None
        return float(np.percentile(np.asarray(vals, dtype=float), q))

    coverage = {
        "mode": "root-complete",
        "n_canonical_positions": len(all_positions),
        "n_branches_planned": len(seeds),
        "n_branches_tried": len(branch_rows),
        "n_branches_skipped": int(sum(skipped.values())),
        "skip_reasons": dict(skipped),
        "branch_evals_budget": int(branch_evals),
        "branch_evals_budget_total": branch_budget_total,
        "n_evals_total": n_evals_total,
        "n_evals_run_total": int(state["n_evals"]),
        "n_partitions_evaluated": int(state["n_evals"]) - n_evals_start,
        "n_distinct_partitions": len(seen_partitions),
        "max_groups": int(max_groups),
        "alloc": str(alloc),
        "alloc_mirror": bool(alloc_mirror),
        "beam_width": int(beam_width),
        "beam_leaves": int(beam_leaves),
        "beam_positions": [float(f) for f in beam_positions],
        "best_rms": float(best_raw["rms"]),
        "best_root_tau": _root_tau_cut(best_tree),
        "best_seed_rms": (seed_values[0] if seed_values else None),
        "rms_distribution": {
            "min": rms_values[0] if rms_values else None,
            "p25": _q(rms_values, 25),
            "median": _q(rms_values, 50),
            "p75": _q(rms_values, 75),
            "max": rms_values[-1] if rms_values else None,
        },
        "seed_rms_distribution": {
            "min": seed_values[0] if seed_values else None,
            "median": _q(seed_values, 50),
            "max": seed_values[-1] if seed_values else None,
        },
        "branches": branch_rows,
    }
    return best_tree, best_c, coverage


def _root_tau_cut(tree) -> float | None:
    """The root cut's position when the root is a tau cut, else None."""
    node = tree["root"]
    if _is_leaf(node) or node.get("axis") != "tau":
        return None
    return float(node["at"])


# --- shared search scaffolding (both optimizers) --------------------------------------
def _new_search_context(
    *,
    model,
    metric,
    metric_blend=0.5,
    empty_penalty,
    score_fn,
    on_eval,
    window,
    min_opacity_delta,
    smooth_window,
    n_splits,
    split_mode,
    rank_mode,
    max_evals,
    max_seconds,
    t0,
    should_stop,
    target_rms,
    plateau_evals,
    plateau_rel,
    min_gap_tau,
    min_gap_lam,
    adjust_steps,
    on_progress,
):
    """Build the shared evaluator + budget + config + history scaffolding.

    Returns (evaluate, state, budget, cfg, history, checkpoint, on_step).
    ``checkpoint(tag, r)`` records the caller-provided raw result (no re-eval).
    """

    def _record_on_eval(n, cost, r):
        # track best rms / plateau for the stopping conditions, then the caller's hook.
        budget.record(float(r["rms"]), n)  # `budget` bound below; evaluate() only runs afterward
        if on_eval is not None:
            on_eval(n, cost, r)

    evaluate, state = make_evaluator(
        model,
        metric=metric,
        metric_blend=metric_blend,
        empty_penalty=empty_penalty,
        score_fn=score_fn,
        on_eval=_record_on_eval,
        window=window,
        min_opacity_delta=min_opacity_delta,
        smooth_window=smooth_window,
        n_splits=n_splits,
        split_mode=split_mode,
        rank_mode=rank_mode,
    )
    budget = _Budget(
        max_evals=max_evals,
        max_seconds=max_seconds,
        state=state,
        t0=t0,
        should_stop=should_stop,
        target_rms=target_rms,
        plateau_evals=plateau_evals,
        plateau_rel=plateau_rel,
    )
    cfg = _Cfg(min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam, adjust_steps=tuple(adjust_steps))

    history: list[dict] = []

    def checkpoint(tag, r):
        """Record a checkpoint with the *raw* rms (one extra eval already done by caller)."""
        history.append(
            {
                "tag": tag,
                "n_evals": state["n_evals"],
                "rms": float(r["rms"]),
                "n_empty": int(r.get("n_empty", 0)),
                "groups": int(r.get("n_groups", 0)),
            }
        )
        if on_progress:
            on_progress(tag, float(r["rms"]), int(r.get("n_groups", 0)), state["n_evals"])

    def on_step(tag, cost, groups):
        """Lightweight live line inside a long block (penalized cost, no extra eval)."""
        if on_progress:
            on_progress(tag, float(cost), int(groups), state["n_evals"])

    return evaluate, state, budget, cfg, history, checkpoint, on_step


def _grow_threshold(grow_tol, grow_tol_rel, ref):
    """Absolute grow bar: explicit `grow_tol`, else `grow_tol_rel` fraction of `ref` rms."""
    return grow_tol if grow_tol is not None else grow_tol_rel * ref


# --- public API -----------------------------------------------------------------
def optimize_qrad(
    tau_edges,
    lambda_edges,
    *,
    flags=None,
    model=None,  # atmosphere to optimize on (validated file under models/; None -> DEFAULT_MODEL)
    grow=True,
    topo: bool | None = None,  # topology search (SPLIT/TRANSPLANT/REALLOC); None -> follow grow
    metric="rms",
    metric_blend=0.5,  # blend weight w in [0, 1] for metric="blend": (1-w)*rms + w*max_abs
    min_gap_tau=MIN_GAP_TAU,
    min_gap_lam=MIN_GAP_LAM,
    empty_penalty=EMPTY_PENALTY,
    adjust_steps=ADJUST_STEPS,
    max_groups=8,
    max_evals=400,
    max_seconds=1800.0,
    grow_tol=None,  # absolute grow threshold; if None, grow_tol_rel * current rms is used
    grow_tol_rel=0.01,  # relative grow threshold (fraction of current rms) when grow_tol is None
    window=None,  # log10 tau_Ross (lo, hi) to score rms/max_abs over (None -> qrad_core.WINDOW)
    target_rms=None,  # early stop once the best raw rms <= this
    plateau_evals=0,  # early stop if best rms hasn't improved over this many evals (0 = off)
    plateau_rel=0.005,  # plateau "improvement" threshold (fraction of the reference rms)
    per_group_lambda=False,
    lambda_edges_per_tau=None,  # per-group-lambda warm start (one lambda-edge list per tau group)
    lambda_per_tau_spec=None,  # CLI spec form (list of comma-separated edge strings, as in tausort main)
    tau_per_lambda=None,  # per-column-tau seed shim (one tau-edge list per lambda column)
    tau_per_lambda_spec=None,  # CLI spec form (list of comma-separated edge strings)
    splits=None,  # split-list warm start (ordered [{axis, tau, lam}] over the 2-edge windows)
    binning_tree=None,  # guillotine-tree warm start {window_tau, window_lam, root}
    beam_width=3,  # rival tree topologies kept in parallel each grow round
    beam_positions=(0.35, 0.5, 0.65),  # split-position fractions tried per (leaf, axis)
    beam_leaves=4,  # widest leaves considered for splitting, per beam tree
    explore=0.05,  # early exploration: adopt non-improving grow rounds within this cost fraction
    explore_rounds=2,  # how many such jumps allowed before the grow bar goes strict
    min_opacity_delta=None,  # min bottom-opacity max/min ratio to split a group (None -> score default)
    smooth_window=None,  # tail-break smoothing window (None -> score default 15)
    n_splits=None,  # opacity segments per group (None -> score default 3; 1 = no opacity split)
    split_mode=None,  # segment placement rule: fitted | equal_count | equal_log_width
    rank_mode=None,  # within-group rank: weighted (kappa*dlambda*B) | raw_kappa
    initial_tau_bins=None,  # staged seeding: N equally-spaced tau cuts, tau-only polish, fine-grid lambda split
    initial_tau_scan=0,  # staged seeding: LHS-scan this many tau-cut sets first, seed from the winner (0 = off)
    freeze_top=True,  # staged seeding: freeze the top tau cut after tau polish (later phases never move/remove it)
    release_root=True,  # final phase: unfreeze the staged tau cut and re-polish it after topo
    release_root_evals=80,  # evaluation allowance for that phase, on top of the search budget
    staged_lambda_n_keep=3,  # staged lambda step: fine-grid survivors polished + returned best-first
    seed=None,  # RNG seed for the tau-cut scan (None = fresh entropy; same seed = reproducible run)
    root_complete=False,  # root-complete staging: seed from every canonical root tau cut
    root_branch_evals=150,  # evaluation allowance per root-complete branch
    root_max_branches=0,  # cap on the number of root-complete branches (0 = all)
    root_beam_width=None,  # beam width inside a branch (None -> the run's beam_width)
    root_beam_leaves=None,  # beam leaves inside a branch (None -> the run's beam_leaves)
    root_beam_positions=None,  # beam split fractions inside a branch (None -> the run's)
    root_positions=None,  # explicit canonical root positions (None -> derive from the atmosphere)
    root_position_min=None,  # keep only canonical positions >= this
    root_position_max=None,  # keep only canonical positions <= this
    root_in_window_tau=None,  # in-window sub-bin tau coords (None -> derive from the atmosphere)
    root_signature_key=None,  # tree -> exact partition key (None -> derive from the atmosphere)
    root_alloc="grid",  # branch allocation step: grid (staged fine grid) | beam | both
    root_alloc_mirror=False,  # also try the mirror (per-column) allocation in the branch grid
    root_alloc_lam_lo=3.5,  # branch grid: lambda range of the allocation scan (log10 A)
    root_alloc_lam_hi=4.0,
    root_alloc_dlam=0.1,
    root_alloc_tau_lo=0.4,  # branch grid: tau range of the allocation scan (-log10 tau)
    root_alloc_tau_hi=2.2,
    root_alloc_dtau=0.2,
    root_on_branch=None,  # callback(row) fired after every root-complete branch (incremental logs)
    score_fn=None,
    on_progress=None,
    on_eval=None,
    on_improve=None,
    should_stop=None,
) -> dict:
    """Minimize the Q_rad residual over the binning. Returns a tree result dict with the
    optimized `binning_tree`, `rms`/`rms0`, `n_evals`, `elapsed`, `n_empty`, and a `history`
    of (n_evals, rms, groups) checkpoints.

    Tree-only: every input shape (an explicit `binning_tree`, `lambda_edges_per_tau`,
    `per_group_lambda`, or shared tau + `flags`) is normalized to a guillotine tree and refined
    via a single seed/grow/polish path. `grow` enables splitting leaves (accepted only when rms
    improves by > grow_tol, default an absolute 0); `topo` (None -> follow `grow`) enables the
    `_topology_search` structural pass (SPLIT/TRANSPLANT/REALLOC, each polished to its position
    optimum; count-neutral under --max-groups except SPLIT below the cap) independently of grow,
    so `--no-grow` + topo still escapes the tau-only basin. `beam_width >= 2` (default 3) runs a
    non-greedy beam search over tree topologies, `beam_width == 1` the greedy grow.
    `on_eval(n_evals, cost, raw_dict)` fires after every evaluation and `should_stop() -> bool`
    is polled at each budget check — both let a caller (e.g. the webapp) show live progress
    and abort a long run gracefully, returning the best binning found so far.
    `on_improve(tree, raw_dict, n_evals)` fires whenever a strictly better binning is found (a
    new global-best penalized cost); `tree` is a deep-copied snapshot of the leaf tiling — used
    by the CLI `--plot` to render every improved binning found during the search.
    `n_splits` sets the number of opacity segments per group (None -> the scorer's default 3;
    1 = no opacity split), `split_mode` the rule that places the segment boundaries and
    `rank_mode` the quantity the within-group rank is built on; all three are forwarded to the
    scorer only when set, so an injected `score_fn` keeps its 4-positional signature.
    `root_complete` replaces the single staged seed by the **root-complete** phase: every
    canonical root tau cut becomes a branch seed and a reduced, allocation-capable pipeline
    runs inside each branch with the root never frozen (`root_branch_evals` per branch,
    `root_max_branches` to cap the number of branches). The run's `coverage` report (the
    scope of the enumeration) is returned in the result dict.
    """
    tau_edges = [float(e) for e in tau_edges]
    lambda_edges = [float(e) for e in lambda_edges]
    n_tau0 = len(tau_edges) - 1
    flags = [bool(b) for b in flags] if flags is not None else [True] * n_tau0
    if len(flags) != n_tau0:
        raise ValueError(f"flags has {len(flags)} entries, expected one per tau group ({n_tau0})")
    _check_feasible(tau_edges, min_gap_tau, "tau")
    _check_feasible(lambda_edges, min_gap_lam, "lambda")

    t0 = time.perf_counter()

    evaluate, state, budget, cfg, history, checkpoint, on_step = _new_search_context(
        model=model,
        metric=metric,
        metric_blend=metric_blend,
        empty_penalty=empty_penalty,
        score_fn=score_fn,
        on_eval=on_eval,
        window=window,
        min_opacity_delta=min_opacity_delta,
        smooth_window=smooth_window,
        n_splits=n_splits,
        split_mode=split_mode,
        rank_mode=rank_mode,
        max_evals=max_evals,
        max_seconds=max_seconds,
        t0=t0,
        should_stop=should_stop,
        target_rms=target_rms,
        plateau_evals=plateau_evals,
        plateau_rel=plateau_rel,
        min_gap_tau=min_gap_tau,
        min_gap_lam=min_gap_lam,
        adjust_steps=adjust_steps,
        on_progress=on_progress,
    )

    # The general-2D optimizer is tree-only: every grouping (explicit guillotine tree,
    # split list, per-tau-group lambda, per-column tau, or shared tau + split flags) is
    # normalized to a guillotine tree and refined via a single seed/grow/polish path.
    # The shim below seeds the working tree from whichever input was passed; every result
    # is a {"tree": True, "binning_tree": ...} dict.

    if binning_tree is not None:
        # Highest seed precedence: an explicit (e.g. --load-tree) tree replaces every other
        # seed shape, and the staged path is skipped for it (initial_tau_bins must be None).
        btree = copy.deepcopy(binning_tree)
    elif splits is not None:
        if len(tau_edges) != 2 or len(lambda_edges) != 2:
            raise ValueError("splits mode needs exactly 2 tau edges + 2 lambda edges (the outer windows)")
        btree = tree_from_splits(tau_edges, lambda_edges, splits)
    elif tau_per_lambda is not None or tau_per_lambda_spec is not None:
        if tau_per_lambda is not None and tau_per_lambda_spec is not None:
            raise ValueError("pass tau_per_lambda or tau_per_lambda_spec, not both")
        cols = (
            [list(x) for x in tau_per_lambda]
            if tau_per_lambda is not None
            else [qrad_core.parse_edge_list(s) for s in tau_per_lambda_spec]
        )
        btree = tree_from_columns(list(lambda_edges), cols)
    elif lambda_edges_per_tau is not None or lambda_per_tau_spec is not None:
        if lambda_edges_per_tau is not None and lambda_per_tau_spec is not None:
            raise ValueError("pass lambda_edges_per_tau or lambda_per_tau_spec, not both")
        lpt0 = (
            [list(x) for x in lambda_edges_per_tau]
            if lambda_edges_per_tau is not None
            else [qrad_core.parse_edge_list(s) for s in lambda_per_tau_spec]
        )
        btree = tree_from_lpt(tau_edges, lpt0)
        if grow and _n_leaves(btree) >= max_groups:
            # The per-group-lambda warm start can already meet/exceed the leaf cap (the webapp's
            # default is 4 tau-groups x 2 lambda-cells = 8 leaves == MAX_GROUPS). With the cap
            # saturated the grow/beam guard `_n_leaves < max_groups` is never true, so the
            # non-greedy beam search never fires and only position-polish runs. Drop the interior
            # lambda cuts -- keep the tau skeleton + lambda window, exactly as the CLI seeds -- so
            # the beam has room to re-discover lambda (and tau) splits up to max_groups. grow=False
            # (refine-only) keeps the fine seed untouched; explicit binning_tree re-runs are above.
            lmin, lmax = float(lambda_edges[0]), float(lambda_edges[-1])
            btree = tree_from_lpt(tau_edges, [[lmin, lmax] for _ in range(n_tau0)])
    elif per_group_lambda:
        btree = tree_from_lpt(tau_edges, [list(lambda_edges) for _ in range(n_tau0)])
    else:
        lmin, lmax = float(lambda_edges[0]), float(lambda_edges[-1])
        btree = tree_from_lpt(tau_edges, [list(lambda_edges) if bool(f) else [lmin, lmax] for f in flags])

    def cost_tree(t):
        # Wrapped evaluator: fires `on_improve` on every strictly better binning (new global-best
        # penalized cost). One hook covers grow, beam, and polish since they all route here.
        nonlocal _best_cost
        c, r = evaluate(binning_tree=t)
        if on_improve is not None and c < _best_cost - 1e-12:
            _best_cost = c
            on_improve(copy.deepcopy(t), r, state["n_evals"])
        return c

    _best_cost = float("inf")
    staged = initial_tau_bins is not None
    _did_scan = False
    coverage = None
    if root_complete:
        # Root-complete staging: the single staged seed is replaced by one branch per
        # canonical root tau cut (see `root_complete_search`). The staged path below is
        # skipped entirely, so the run's whole evaluation budget belongs to the branches.
        rms0 = float("nan")
    elif staged:
        # Staged seeding overrides every other seed shape: N equally-spaced tau cuts over the
        # outer tau window, tau-only position polish, then the deterministic fine-grid lambda
        # step -- then the normal grow/polish/topology path below. When the grid cannot run
        # (leaf cap full, budget exhausted) or yields nothing, the tau-only tree stands as-is.
        if int(initial_tau_bins) > max_groups:
            raise ValueError(f"--initial-tau-bins={initial_tau_bins} needs room under --max-groups={max_groups}")
        if int(initial_tau_scan) > 0:
            # LHS tau-cut scan first: the winner's tau cuts replace the uniform seed.
            seeds = scan_tau_seeds(
                int(initial_tau_scan),
                [tau_edges[0], tau_edges[-1]],
                [lambda_edges[0], lambda_edges[-1]],
                int(initial_tau_bins),
                min_gap_tau=min_gap_tau,
                cost_tree=cost_tree,
                budget=budget,
                rng=seed,
            )
            if seeds:
                _did_scan = True
                btree = seeds[0][1]
            else:
                btree = staged_seed_tree(
                    [tau_edges[0], tau_edges[-1]],
                    [lambda_edges[0], lambda_edges[-1]],
                    int(initial_tau_bins),
                    min_gap_tau=min_gap_tau,
                )
        else:
            btree = staged_seed_tree(
                [tau_edges[0], tau_edges[-1]],
                [lambda_edges[0], lambda_edges[-1]],
                int(initial_tau_bins),
                min_gap_tau=min_gap_tau,
            )
        rms0_r = evaluate(binning_tree=btree)[1]  # rms of the staged seed binning
        rms0 = float(rms0_r["rms"])
        if not budget.exhausted():
            checkpoint("start", rms0_r)  # seed scored first: plan order matches fire order
            if _did_scan:
                # Tau-scan winner already scored in the scan: reuse, no extra eval.
                checkpoint("tau-scan", evaluate(binning_tree=btree)[1])
            # (2) tau-only polish of the N-bin seed, then (3) the fine-grid lambda step.
            btree, _ = _block_fixed_point_tree(
                btree,
                cost_tree,
                cfg=cfg,
                budget=budget,
                min_gap_tau=min_gap_tau,
                min_gap_lam=min_gap_lam,
                report=on_step,
            )
            checkpoint("staged-tau", evaluate(binning_tree=btree)[1])
            _best_cost = cost_tree(btree)
            if _n_leaves(btree) + 2 <= max_groups and not budget.exhausted():
                # Flipped bottom-region scan: freeze the top cut, exhaustively enumerate the
                # (L, tau-cut combinations) photospheric grid over the asymmetric allocations
                # (depth stacked in one lambda column, the other undivided), take the winner
                # and checkpoint staged-lambda.
                _top = max(_tau_cuts_sorted(btree), default=float(tau_edges[-1]))
                if freeze_top:
                    freeze_tau_cuts(btree, top_only=True)
                _n_cuts = int(max_groups) - 3  # deep leaf (1) + 2 column floors (2) + cuts = max_groups
                seeds = scan_bottom_fine_grid(
                    [tau_edges[0], tau_edges[-1]],
                    [lambda_edges[0], lambda_edges[-1]],
                    _top,
                    min_gap_tau=min_gap_tau,
                    min_gap_lam=min_gap_lam,
                    n_keep=int(staged_lambda_n_keep),
                    allocations=((_n_cuts, 0), (0, _n_cuts)),
                    cost_tree=cost_tree,
                    budget=budget,
                    freeze_top=freeze_top,
                )
                if seeds:
                    btree, _best_cost = seeds[0][1], seeds[0][0]
                    checkpoint("staged-lambda", evaluate(binning_tree=btree)[1])
            if freeze_top:  # top seed cut fixed: later phases never move/remove it
                freeze_tau_cuts(btree, top_only=True)
    else:
        rms0_r = evaluate(binning_tree=btree)[1]  # rms of the user's seed binning
        rms0 = float(rms0_r["rms"])

    def _refine(seed_tree):
        """grow -> polish -> topology search from one seed tree. Returns (tree, penalized cost).
        Captures cfg/budget/cost_tree/on_step/checkpoint from the enclosing scope."""
        tree = copy.deepcopy(seed_tree)
        best = cost_tree(tree)
        if not staged:  # staged path already checkpointed "start" at the seed
            checkpoint("start", evaluate(binning_tree=tree)[1])
        # Grow FIRST so the budget builds structure (each grow cheaply refines only its new cut);
        # a heavy refine of the coarse seed up front would exhaust the budget before a leaf is split.
        if grow:
            ref = budget.best_rms if budget.best_rms != float("inf") else best
            gtol = _grow_threshold(grow_tol, grow_tol_rel, ref)
            if beam_width >= 2:
                tree, best = _beam_grow_tree(
                    tree,
                    cost_tree,
                    cfg=cfg,
                    budget=budget,
                    min_gap_tau=min_gap_tau,
                    min_gap_lam=min_gap_lam,
                    max_groups=max_groups,
                    beam_width=beam_width,
                    beam_positions=tuple(beam_positions),
                    beam_leaves=beam_leaves,
                    grow_tol=gtol,
                    explore=explore,
                    explore_rounds=explore_rounds,
                    report=on_step,
                )
            else:
                while _n_leaves(tree) < max_groups and not budget.exhausted():
                    cand = _grow_tree(
                        tree,
                        cost_tree,
                        cfg=cfg,
                        budget=budget,
                        min_gap_tau=min_gap_tau,
                        min_gap_lam=min_gap_lam,
                        light=True,
                    )
                    if cand is None:
                        break
                    ctree, cbest = cand
                    if (best - cbest) > gtol:
                        tree, best = ctree, cbest
                        budget.reset_plateau(state["n_evals"])
                        checkpoint("grow", evaluate(binning_tree=tree)[1])
                    else:
                        break
        if not budget.exhausted():
            tree, best = _block_fixed_point_tree(
                tree,
                cost_tree,
                cfg=cfg,
                budget=budget,
                min_gap_tau=min_gap_tau,
                min_gap_lam=min_gap_lam,
                report=on_step,
            )
            checkpoint("blocks", evaluate(binning_tree=tree)[1])
        # Topology local search: escape the tau-only (or lambda-only) basin the grow can settle into
        # -- a lambda split of the photospheric group only pays once tau is resolved, so the raw-scored
        # grow prunes it. Structural moves (split / reallocate a cut to the other axis), each polished
        # to its position optimum; bounded by the remaining budget; never worsens. Beam/non-greedy
        # only: greedy (beam_width == 1) is the fast fallback and stays as the grow left it.
        if (grow if topo is None else topo) and beam_width >= 2 and not budget.exhausted():
            tree, best = _topology_search(
                tree,
                cost_tree,
                cfg=cfg,
                budget=budget,
                max_groups=max_groups,
                min_gap_tau=min_gap_tau,
                min_gap_lam=min_gap_lam,
                report=on_step,
            )
            checkpoint("topo", evaluate(binning_tree=tree)[1])
        # Root release: the staged pipeline freezes the top tau cut for the expensive
        # bottom-region scan, and no later phase may move it. That freeze buys search time,
        # not accuracy -- on final trees a 1-D sweep of only this cut improves most winners.
        # Unfreeze it and re-polish it here, after the topology has settled, so the tree is
        # positioned optimally in the one coordinate staging could not revisit.
        if release_root:
            path = release_root_cut(tree)
            if path is not None:
                # The release is a fixed, small allowance on top of the search budget: growth
                # may have consumed the whole budget, and a release starved of evaluations
                # would scan only one side of the cut.
                saved_max = budget.max_evals
                budget.max_evals = state["n_evals"] + int(release_root_evals)
                tree, best = _release_root_scan(
                    tree,
                    path,
                    cost_tree,
                    cfg=cfg,
                    budget=budget,
                    min_gap_tau=min_gap_tau,
                    min_gap_lam=min_gap_lam,
                    best=best,
                    report=on_step,
                )
                tree, best = _block_fixed_point_tree(
                    tree,
                    cost_tree,
                    cfg=cfg,
                    budget=budget,
                    min_gap_tau=min_gap_tau,
                    min_gap_lam=min_gap_lam,
                    report=on_step,
                )
                budget.max_evals = saved_max
                checkpoint("root-release", evaluate(binning_tree=tree)[1])
        return tree, best

    if root_complete:
        # Root-complete staging: one branch per canonical root tau cut. The canonical
        # positions come from the atmosphere's own sub-bin geometry (the score is
        # piecewise constant in the cut position), so the enumeration is exhaustive in
        # the root position -- what it is *not* is a global optimum certificate.
        inv = None
        if root_positions is None or root_in_window_tau is None or root_signature_key is None:
            inv = qrad_core.inv_for(model)
        _tw = (float(tau_edges[0]), float(tau_edges[-1]))
        _lw = (float(lambda_edges[0]), float(lambda_edges[-1]))
        if root_positions is not None:
            positions = [float(p) for p in root_positions]
        else:
            positions = canonical_tau_positions(inv, tau_window=_tw, lam_window=_lw, min_gap=min_gap_tau)
        n_positions_found = len(positions)
        if root_position_min is not None:
            positions = [p for p in positions if p >= float(root_position_min)]
        if root_position_max is not None:
            positions = [p for p in positions if p <= float(root_position_max)]
        _iw = root_in_window_tau
        if _iw is None:
            _iw = in_window_tau_coords(inv, tau_window=_tw, lam_window=_lw)
        _sig_key = root_signature_key
        if _sig_key is None:

            def _sig_key(t):
                return partition_key(partition_signature(t, inv["tau_at_lam1"], inv["wl_centers"]))

        btree, _best_cost, coverage = root_complete_search(
            positions,
            tau_window=_tw,
            lam_window=_lw,
            cost_tree=cost_tree,
            evaluate=evaluate,
            cfg=cfg,
            budget=budget,
            state=state,
            min_gap_tau=min_gap_tau,
            min_gap_lam=min_gap_lam,
            max_groups=max_groups,
            branch_evals=int(root_branch_evals),
            max_branches=int(root_max_branches),
            beam_width=int(root_beam_width) if root_beam_width else int(beam_width),
            beam_positions=tuple(root_beam_positions) if root_beam_positions else tuple(beam_positions),
            beam_leaves=int(root_beam_leaves) if root_beam_leaves else int(beam_leaves),
            grow_tol=grow_tol,
            grow_tol_rel=grow_tol_rel,
            explore=explore,
            explore_rounds=explore_rounds,
            alloc=str(root_alloc),
            alloc_mirror=bool(root_alloc_mirror),
            alloc_lam_lo=root_alloc_lam_lo,
            alloc_lam_hi=root_alloc_lam_hi,
            alloc_dlam=root_alloc_dlam,
            alloc_tau_lo=root_alloc_tau_lo,
            alloc_tau_hi=root_alloc_tau_hi,
            alloc_dtau=root_alloc_dtau,
            in_window_tau=_iw,
            signature_key=_sig_key,
            on_branch=root_on_branch,
            on_progress=on_progress,
            checkpoint=checkpoint,
        )
        coverage["n_canonical_positions_found"] = n_positions_found
        coverage["position_filter"] = {
            "min": root_position_min,
            "max": root_position_max,
            "explicit": None if root_positions is None else len(root_positions),
        }
        rms0 = float(coverage["best_seed_rms"] or float("nan"))
    else:
        btree, _best_cost = _refine(btree)
    final_r = evaluate(binning_tree=btree)[1]
    if root_complete:
        checkpoint("root-complete", final_r)
    return {
        "binning_tree": _round_tree(btree),
        "tree": True,
        "rms": float(final_r["rms"]),
        "rms0": rms0,
        "n_empty": int(final_r.get("n_empty", 0)),
        "n_leaves": _n_leaves(btree),
        "n_bands_total": int(final_r.get("n_groups", 0)),
        "n_splits": int(final_r.get("n_splits", 3)),
        "n_evals": state["n_evals"],
        "elapsed": round(time.perf_counter() - t0, 2),
        "stop_reason": budget.stop_reason or "converged",
        "window": list(final_r.get("window", [])),
        "root_complete": bool(root_complete),
        "coverage": coverage,
        "history": history,
    }


# --- CLI ------------------------------------------------------------------------
app = typer.Typer(add_completion=False, help="Optimize the opacity binning to minimize the Q_rad residual.")


def _flags_str(flags) -> str:
    return "".join("1" if b else "0" for b in flags)


@app.command()
def main(
    tau_bin_edges: list[float] = typer.Option(
        [-0.63, 0.3488, 1.2275, 2.885, 7.0], "--tau-bin-edges", help="Interior+outer tau edges (use = for negatives)."
    ),
    lambda_bin_edges: list[float] = typer.Option([3.0, 3.8, 5.0], "--lambda-bin-edges", help="Lambda-cell edges."),
    model: str = typer.Option(
        "", "--model", help="Atmosphere under models/ to optimize on (default: G2_1D.dat). Must pass validation."
    ),
    split_lambda: str = typer.Option("", "--split-lambda", help="Per-tau-group 0/1 split flags (default all-on)."),
    grow: bool = typer.Option(True, "--grow/--no-grow", help="Allow growing the tau-group count."),
    topo: bool | None = typer.Option(
        None,
        "--topo/--no-topo",
        help="Run the topology search (SPLIT/TRANSPLANT/REALLOC). Default follows --grow; "
        "--no-grow --topo polishes + restructures without beam growth.",
    ),
    per_group_lambda: bool = typer.Option(
        False, "--per-group-lambda/--shared-lambda", help="Give each tau group its own lambda split."
    ),
    metric: str = typer.Option("rms", "--metric", help="Objective: rms | maxabs | blend."),
    metric_blend: float = typer.Option(
        0.5,
        "--metric-blend",
        help="Blend weight w in [0, 1] for --metric blend: (1-w)*rms + w*maxabs (0 = rms, 1 = maxabs).",
    ),
    min_gap_tau: float = typer.Option(MIN_GAP_TAU, "--min-gap-tau"),
    min_gap_lam: float = typer.Option(MIN_GAP_LAM, "--min-gap-lam"),
    min_opacity_delta: float = typer.Option(
        1.0,
        "--min-opacity-delta",
        help="Only split a group into low/mid/high when its bottom opacity max/min >= this (1 = always split).",
    ),
    smooth_window: int = typer.Option(
        15,
        "--smooth-window",
        help="Tail-break smoothing window for the split segmentation (default 15; 7 = old behaviour).",
    ),
    n_splits: int = typer.Option(
        3,
        "--n-splits",
        help="Opacity segments per group (3 = low/mid/high, the default; 1 = no opacity split).",
    ),
    split_mode: str = typer.Option(
        "fitted",
        "--split-mode",
        help="Segment placement rule: fitted (least-squares tail break) | equal_count | equal_log_width.",
    ),
    rank_mode: str = typer.Option(
        "weighted",
        "--rank-mode",
        help="Within-group rank of the opacity segments: weighted (kappa*dlambda*B) | raw_kappa.",
    ),
    max_groups: int = typer.Option(8, "--max-groups"),
    initial_tau_bins: int = typer.Option(
        3,
        help="Staged seeding: start from N equally-spaced tau cuts (0 = off), polish tau positions, "
        "run the fine-grid lambda step, then run the normal grow/polish path.",
    ),
    initial_tau_scan: int = typer.Option(
        64,
        "--initial-tau-scan",
        help="Staged seeding: LHS-scan NUM tau-cut sets on the dtau grid and seed from the winner (0 = off).",
    ),
    seed: int = typer.Option(
        None,
        "--seed",
        help="RNG seed for the staged tau-cut scan (same seed = reproducible run; omit = fresh entropy).",
    ),
    freeze_top: bool = typer.Option(
        True,
        "--freeze-top/--no-freeze-top",
        help="Staged seeding: freeze the top tau cut after tau polish (later phases never move/remove it).",
    ),
    release_root: bool = typer.Option(
        True,
        "--release-root/--no-release-root",
        help="Final phase: unfreeze the staged tau cut after topology and re-polish it "
        "(the freeze is a search-cost decision, not an optimality claim).",
    ),
    release_root_evals: int = typer.Option(
        80,
        "--release-root-evals",
        help="Evaluation allowance for the root-release phase, on top of the search budget.",
    ),
    root_complete: bool = typer.Option(
        False,
        "--root-complete/--no-root-complete",
        help="Root-complete staging: seed the search from every canonical root tau cut and run a "
        "reduced, allocation-capable branch pipeline in each (the root is never frozen).",
    ),
    root_branch_evals: int = typer.Option(
        150,
        "--root-branch-evals",
        help="Evaluation allowance per root-complete branch.",
    ),
    root_max_branches: int = typer.Option(
        0,
        "--root-max-branches",
        help="Cap the number of root-complete branches (0 = all canonical root positions).",
    ),
    root_beam_width: int = typer.Option(
        0,
        "--root-beam-width",
        help="Beam width inside a root-complete branch (0 = use --beam-width).",
    ),
    root_beam_leaves: int = typer.Option(
        0,
        "--root-beam-leaves",
        help="Widest leaves considered per beam tree inside a branch (0 = use --beam-leaves).",
    ),
    root_beam_positions: list[float] = typer.Option(
        [],
        "--root-beam-positions",
        help="Split-position fractions tried per (leaf, axis) inside a branch (empty = use --beam-positions).",
    ),
    root_position_min: float = typer.Option(
        0.0,
        "--root-position-min",
        help="Keep only canonical root positions >= this (0 = no lower bound).",
    ),
    root_position_max: float = typer.Option(
        0.0,
        "--root-position-max",
        help="Keep only canonical root positions <= this (0 = no upper bound).",
    ),
    root_alloc: str = typer.Option(
        "grid",
        "--root-alloc",
        help="Branch allocation step: grid (the staged bottom-region fine grid, re-rooted) | "
        "beam (the generic beam grow) | both.",
    ),
    root_alloc_mirror: bool = typer.Option(
        False,
        "--root-alloc-mirror/--no-root-alloc-mirror",
        help="Also try the mirror (tau stack in the other lambda column) allocation in the branch grid.",
    ),
    root_alloc_lam_lo: float = typer.Option(3.5, "--root-alloc-lam-lo", help="Branch grid: lower lambda bound."),
    root_alloc_lam_hi: float = typer.Option(4.0, "--root-alloc-lam-hi", help="Branch grid: upper lambda bound."),
    root_alloc_dlam: float = typer.Option(0.1, "--root-alloc-dlam", help="Branch grid: lambda step."),
    root_alloc_tau_lo: float = typer.Option(0.4, "--root-alloc-tau-lo", help="Branch grid: lower tau bound."),
    root_alloc_tau_hi: float = typer.Option(2.2, "--root-alloc-tau-hi", help="Branch grid: upper tau bound."),
    root_alloc_dtau: float = typer.Option(0.2, "--root-alloc-dtau", help="Branch grid: tau step."),
    max_evals: int = typer.Option(400, "--max-evals"),
    max_seconds: float = typer.Option(1800.0, "--max-seconds"),
    window_lo: float = typer.Option(-5.0, "--window-lo", help="Score rms/maxabs over log10(tau_Ros) >= this."),
    window_hi: float = typer.Option(3.0, "--window-hi", help="Score rms/maxabs over log10(tau_Ros) <= this."),
    target_rms: float = typer.Option(0.0, "--target-rms", help="Stop once rms <= this (0 = off)."),
    plateau_evals: int = typer.Option(0, "--plateau-evals", help="Stop if rms stalls this many evals (0 = off)."),
    grow_tol_rel: float = typer.Option(
        0.01, "--grow-tol-rel", help="Grow a tau group only if rms improves > this frac."
    ),
    save_plot: str = typer.Option("", "--save-plot", help="Write a before/after Q/rho plot to this path."),
    save_dat: bool = typer.Option(
        False, "--save-dat/--no-save-dat", help="After optimizing, write the optimized binning's kappa .dat table."
    ),
    plot: str = typer.Option(
        "",
        "--plot",
        help="Directory: write a tau-lambda binning plot for every improved binning found during the search.",
    ),
    beam_width: int = typer.Option(
        3, "--beam-width", help="Rival tree topologies kept in parallel each grow round (1 = greedy grow)."
    ),
    beam_leaves: int = typer.Option(
        4, "--beam-leaves", help="Widest leaves considered for splitting, per beam tree (beam_width >= 2)."
    ),
    beam_positions: list[float] = typer.Option(
        [0.35, 0.5, 0.65], "--beam-positions", help="Split-position fractions tried per (leaf, axis) (beam_width >= 2)."
    ),
    plot_every: int = typer.Option(
        0,
        "--plot-every",
        help="With --plot: also save a tiling frame every N evals (not just improvements), "
        "so the animation covers every step. 0 = improvements only.",
    ),
    save_tree_path: str = typer.Option(
        "",
        "--save-tree",
        help="Write the result binning_tree to this JSON path after optimizing (round-trip exact via load-tree).",
    ),
    load_tree_path: str = typer.Option(
        "",
        "--load-tree",
        help="Load a saved binning_tree JSON as the warm start (highest seed precedence; "
        "staged seeding is skipped when loaded).",
    ),
):
    model_name = qrad_core._model_name(model or None)
    report = qrad_core.validate_model_file(qrad_core.MODELS_DIR / model_name)
    if not report["ok"]:
        raise typer.BadParameter(f"model models/{model_name} is not valid: {report['error']}")
    if plot_every and not plot.strip():
        raise typer.BadParameter("--plot-every requires --plot (no directory to write frames to).")
    if metric not in ("rms", "maxabs", "blend"):
        raise typer.BadParameter(f"--metric must be rms|maxabs|blend, got {metric!r}")
    if not 0.0 <= metric_blend <= 1.0:
        raise typer.BadParameter(f"--metric-blend must be in [0, 1], got {metric_blend!r}")

    print("[startup] precomputing invariants (reads the ODF; ~10-30s)...")
    try:
        qrad_core.require_data_files()
    except qrad_core.MissingDataError as e:
        raise typer.BadParameter(str(e))
    qrad_core.precompute(model_name)

    n_tau = len(tau_bin_edges) - 1
    flags = parse_split_lambda(split_lambda) if split_lambda.strip() else [True] * n_tau
    if len(flags) != n_tau:
        raise typer.BadParameter(f"--split-lambda has {len(flags)} entries, expected {n_tau}")

    print(
        f"[qrad-opt] atmosphere=models/{model_name} metric={metric} blend={metric_blend} beam_width={beam_width} grow={grow}"
    )
    print(f"[qrad-opt] start: tau={_fmt(tau_bin_edges)} lam={_fmt(lambda_bin_edges)} flags={_flags_str(flags)}")

    def _progress(tag, value, groups, n):
        print(f"  [{n:4d} evals] {tag:8s} rms={value:.4e} groups={groups}")

    plot_dir = Path(plot).expanduser() if plot.strip() else None
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)
        print(f"[qrad-opt] binning plots -> {plot_dir}")
    _plot_seen: set[tuple] = set()
    _plot_n = [0]
    _rms_hist: list[tuple[int, float]] = []  # best-so-far (n_evals, rms) for the top strip

    def _on_improve(tree, r, n_evals):
        if plot_dir is None:
            return
        sig = _tree_signature(tree)  # dedupe identical tilings (e.g. sub-1e-3 position wiggles)
        if sig in _plot_seen:
            return
        _plot_seen.add(sig)
        _plot_n[0] += 1
        _rms_hist.append((int(n_evals), float(r["rms"])))
        out = plot_dir / f"frame_{n_evals:05d}_rms_{float(r['rms']):.3e}.png"
        _plot_tree_binning(
            tree,
            out,
            rms=float(r["rms"]),
            n_empty=int(r.get("n_empty", 0)),
            groups=int(r.get("n_groups", 0)),
            n_evals=n_evals,
            seq=_plot_n[0],
            model=model_name,
            rms_history=list(_rms_hist),
        )

    _plot_every = [0]  # evals since last --plot-every frame

    def _on_eval_frame(n_evals, cost, r):
        # --plot-every N: save a frame every N evals (any tiling, not just improvements).
        # Same frame_NNNNN_rms_*.png naming as improvements, so one glob covers every step.
        # The scorer raw dict carries group_tau/lam_edges; pass them as display rects.
        if plot_dir is None or not plot_every or plot_every < 1:
            return
        if not isinstance(r, dict) or r.get("group_tau_edges") is None:
            return
        _plot_every[0] += 1
        if _plot_every[0] < plot_every:
            return
        _plot_every[0] = 0
        _plot_n[0] += 1
        _rms_hist.append((int(n_evals), float(r.get("rms", cost))))
        gte = np.asarray(r["group_tau_edges"], dtype=float)
        gle = np.asarray(r["group_lam_edges"], dtype=float)
        rects = [(float(a), float(b), float(c), float(d)) for (a, b), (c, d) in zip(gte, gle)]
        tw = (float(gte[:, 0].min()), float(gte[:, 1].max()))
        lw = (float(gle[:, 0].min()), float(gle[:, 1].max()))
        out = plot_dir / f"frame_{n_evals:05d}_rms_{float(r.get('rms', cost)):.3e}.png"
        _plot_tree_binning(
            {"rects": rects, "window_tau": list(tw), "window_lam": list(lw)},
            out,
            rms=float(r.get("rms", cost)),
            n_empty=int(r.get("n_empty", 0)),
            groups=int(r.get("n_groups", 0)),
            n_evals=n_evals,
            seq=_plot_n[0],
            model=model_name,
            rms_history=list(_rms_hist),
        )

    loaded_tree = None
    if load_tree_path.strip():
        try:
            loaded_tree = load_tree(load_tree_path.strip(), min_gap_tau=min_gap_tau, min_gap_lam=min_gap_lam)
        except ValueError as e:
            raise typer.BadParameter(str(e))
    result = optimize_qrad(
        tau_bin_edges,
        lambda_bin_edges,
        flags=flags,
        model=model_name,
        grow=grow,
        topo=topo,
        metric=metric,
        metric_blend=metric_blend,
        min_gap_tau=min_gap_tau,
        min_gap_lam=min_gap_lam,
        max_groups=max_groups,
        max_evals=max_evals,
        max_seconds=max_seconds,
        window=(window_lo, window_hi),
        target_rms=(target_rms if target_rms > 0 else None),
        plateau_evals=plateau_evals,
        grow_tol_rel=grow_tol_rel,
        per_group_lambda=per_group_lambda,
        beam_width=beam_width,
        beam_positions=tuple(beam_positions),
        beam_leaves=beam_leaves,
        min_opacity_delta=min_opacity_delta,
        smooth_window=smooth_window,
        n_splits=n_splits,
        split_mode=split_mode,
        rank_mode=rank_mode,
        binning_tree=loaded_tree,
        initial_tau_bins=None if loaded_tree is not None else (initial_tau_bins if initial_tau_bins else None),
        initial_tau_scan=(
            0 if loaded_tree is not None else (initial_tau_scan if initial_tau_scan and initial_tau_bins else 0)
        ),
        seed=seed,
        freeze_top=freeze_top,
        release_root=release_root,
        release_root_evals=release_root_evals,
        root_complete=root_complete,
        root_branch_evals=root_branch_evals,
        root_max_branches=root_max_branches,
        root_beam_width=root_beam_width or None,
        root_beam_leaves=root_beam_leaves or None,
        root_beam_positions=tuple(root_beam_positions) if root_beam_positions else None,
        root_position_min=root_position_min or None,
        root_position_max=root_position_max or None,
        root_alloc=root_alloc,
        root_alloc_mirror=root_alloc_mirror,
        root_alloc_lam_lo=root_alloc_lam_lo,
        root_alloc_lam_hi=root_alloc_lam_hi,
        root_alloc_dlam=root_alloc_dlam,
        root_alloc_tau_lo=root_alloc_tau_lo,
        root_alloc_tau_hi=root_alloc_tau_hi,
        root_alloc_dtau=root_alloc_dtau,
        on_progress=_progress,
        on_eval=_on_eval_frame if plot_dir and plot_every else None,
        on_improve=_on_improve if plot_dir else None,
    )

    imp = (result["rms0"] - result["rms"]) / result["rms0"] * 100.0
    print("\n[qrad-opt] DONE")
    print(f"  rms: {result['rms0']:.4e} -> {result['rms']:.4e}  ({imp:+.1f}%)")
    print(f"  general-2D tree: {result['n_leaves']} leaf bands, n_empty={result['n_empty']}")
    print(f"  {result['n_evals']} evals in {result['elapsed']}s")
    cov = result.get("coverage")
    if cov:
        dist = cov["rms_distribution"]
        print("  [coverage] root-complete scope report")
        print(
            f"    canonical root positions: {cov['n_canonical_positions']}  "
            f"branches tried: {cov['n_branches_tried']}  skipped: {cov['n_branches_skipped']} {cov['skip_reasons']}"
        )
        print(
            f"    eval budget: {cov['branch_evals_budget']}/branch, "
            f"{cov['branch_evals_budget_total']} planned, {cov['n_evals_total']} used"
        )
        print(f"    partitions: {cov['n_distinct_partitions']} distinct of {cov['n_partitions_evaluated']} evaluated")
        print(
            f"    branch rms: min {dist['min']:.4e}  p25 {dist['p25']:.4e}  median {dist['median']:.4e}  "
            f"p75 {dist['p75']:.4e}  max {dist['max']:.4e}"
        )
        print(f"    best root tau cut: {cov['best_root_tau']}")
        if cov.get("best_seed_rms") is not None:
            print(f"    best bare root-cut seed rms: {cov['best_seed_rms']:.4e} (the 'from' value above)")
    if plot_dir:
        print(f"  binning plots -> {plot_dir} ({_plot_n[0]} improved binnings)")
        # Always emit the final optimized tiling alongside the per-improvement frames.
        final_plot = plot_dir / "final.png"
        _plot_tree_binning(
            result["binning_tree"],
            final_plot,
            rms=result["rms"],
            n_empty=result["n_empty"],
            groups=result["n_leaves"],
            n_evals=result["n_evals"],
            model=model_name,
            rms_history=list(_rms_hist),
        )
        print(f"  final binning -> {final_plot}")

    if save_plot:
        seed_tree = tree_from_lpt(
            tau_bin_edges,
            [[lambda_bin_edges[0], lambda_bin_edges[-1]] for _ in range(len(tau_bin_edges) - 1)],
        )
        _plot_before_after(
            seed_tree,
            result["binning_tree"],
            save_plot,
            model_name,
            min_opacity_delta=min_opacity_delta,
            smooth_window=smooth_window,
            n_splits=n_splits,
        )
        print(f"  before/after plot -> {save_plot}")

    if save_dat:
        written, _name = qrad_core.save_kappa_dat(
            None,
            None,
            None,
            model_name,
            binning_tree=result["binning_tree"],
            min_opacity_delta=min_opacity_delta,
            smooth_window=smooth_window,
            n_splits=n_splits,
            split_mode=split_mode,
        )
        print(f"  kappa table -> {written}")

    if save_tree_path.strip():
        written_tree = save_tree(result["binning_tree"], save_tree_path.strip())
        print(f"  binning tree -> {written_tree}")


def _fmt(edges) -> str:
    return "[" + ", ".join(f"{float(e):.4g}" for e in edges) + "]"


def _tree_bands_str(tree) -> str:
    """One line per leaf rectangle (tau window, lambda window) — the general-2D bands."""
    rects = list(_leaf_rects(tree["root"], _root_rect(tree)))
    return "\n    ".join(f"tau[{tlo:.3f},{thi:.3f}] lam[{llo:.3f},{lhi:.3f}]" for tlo, thi, llo, lhi in rects)


def _plot_before_after(
    before_tree, after_tree, path, model=None, min_opacity_delta=None, smooth_window=None, n_splits=None
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _kw = {} if min_opacity_delta is None else {"min_opacity_delta": min_opacity_delta}
    if smooth_window is not None:
        _kw["smooth_window"] = smooth_window
    if n_splits is not None:
        _kw["n_splits"] = int(n_splits)
    a = qrad_core.score_binning(None, None, None, model, binning_tree=before_tree, **_kw)
    b = qrad_core.score_binning(None, None, None, model, binning_tree=after_tree, **_kw)
    ltau, rho = a["ltau"], a["rho"]
    order = np.argsort(ltau)
    win = (ltau[order] >= qrad_core.WINDOW[0] - 1.0) & (ltau[order] <= qrad_core.WINDOW[1] + 1.0)
    idx = order[win]

    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(ltau[idx], a["q_full"][idx] / rho[idx], color="#3ecf8e", lw=2, label="full ODF (reference)")
    ax[0].plot(
        ltau[idx], a["q"][idx] / rho[idx], color="#5b9bd5", lw=1.6, ls="--", label=f"before (rms={a['rms']:.2e})"
    )
    ax[0].plot(ltau[idx], b["q"][idx] / rho[idx], color="#ff9d3c", lw=2.2, label=f"after (rms={b['rms']:.2e})")
    ax[0].set_ylabel("Q / rho [erg/g/s]")
    ax[0].legend(fontsize=9)
    ax[0].set_title(f"Q_rad binning optimization (models/{qrad_core._model_name(model)})")
    ax[1].axhline(0, color="#888", lw=0.8)
    ax[1].plot(ltau[idx], a["resid"][idx], color="#5b9bd5", lw=1.6, ls="--", label="before - full")
    ax[1].plot(ltau[idx], b["resid"][idx], color="#ff9d3c", lw=2.2, label="after - full")
    ax[1].set_ylabel("(Q - Q_full) / rho")
    ax[1].set_xlabel("log10 tau_Ros")
    ax[1].set_xlim(qrad_core.WINDOW[1], qrad_core.WINDOW[0])
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_tree_binning(
    tree,
    path,
    *,
    rms=None,
    n_empty=None,
    groups=None,
    n_evals=None,
    seq=None,
    model=None,
    rms_history=None,
):
    """Render a binning tree's tau-lambda leaf rectangles to `path` (one patch per group).

    With ``rms_history`` (list of (n_evals, rms) best-so-far points), a small rms-vs-evals
    strip spans the top showing the full trajectory with the current point marked.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rects = list(_leaf_rects(tree["root"], _root_rect(tree))) if "root" in tree else list(tree["rects"])
    wt, wl = tree["window_tau"], tree["window_lam"]
    cmap = plt.get_cmap("tab20")

    if rms_history:
        fig, (ax_top, ax) = plt.subplots(
            2, 1, figsize=(7.5, 6.8), gridspec_kw={"height_ratios": [1, 4], "hspace": 0.35}
        )
        xs = [p[0] for p in rms_history]
        ys = [p[1] for p in rms_history]
        ax_top.plot(xs, ys, color="#1f5fa8", lw=1.6, marker="o", ms=3)
        ax_top.set_yscale("log")
        ax_top.set_ylabel("rms", fontsize=9)
        ax_top.tick_params(labelsize=8)
        ax_top.grid(True, color="#ddd", lw=0.5, which="both")
        if n_evals is not None and rms is not None:
            ax_top.plot([n_evals], [rms], marker="o", ms=7, color="red", zorder=5)
        if len(xs) > 1:
            ax_top.set_xlim(0, max(xs) * 1.05)
    else:
        fig, ax = plt.subplots(figsize=(7.5, 6))
        ax_top = None
    for i, (tlo, thi, llo, lhi) in enumerate(rects):
        ax.add_patch(
            Rectangle((llo, tlo), lhi - llo, thi - tlo, facecolor=cmap(i % 20), edgecolor="black", lw=1.4, alpha=0.5)
        )
        ax.text(
            0.5 * (llo + lhi), 0.5 * (tlo + thi), str(i + 1), ha="center", va="center", fontsize=9, fontweight="bold"
        )
    # Overlay the actual ODF sub-bins: each plotted at (log10 lambda, -log10 tau_Ros(tau_lambda=1)),
    # coloured by the leaf rectangle it falls into so the data is visible against the bins.
    if model is not None:
        inv = qrad_core.precompute(model)
        xs = np.asarray(inv["bin_x_all"], dtype=float)
        ys = np.asarray(inv["bin_y_all"], dtype=float)
        skip = int(getattr(qrad_core, "SKIP", 0) or 0)
        if skip:
            xs, ys = xs[skip:], ys[skip:]
        leaf = np.full(xs.shape, -1, dtype=int)  # point-in-rectangle -> matches the patch colours exactly
        for i, (tlo, thi, llo, lhi) in enumerate(rects):
            m = (leaf == -1) & (xs >= llo) & (xs <= lhi) & (ys >= tlo) & (ys <= thi)
            leaf[m] = i
        inside = leaf >= 0
        if inside.any():
            ax.scatter(xs[inside], ys[inside], s=5, c=cmap(leaf[inside] % 20), edgecolor="none", alpha=0.8, zorder=3)
        if (~inside).any():
            ax.scatter(xs[~inside], ys[~inside], s=4, c="#666", edgecolor="none", alpha=0.4, zorder=3)
    ax.set_xlim(float(wl[0]), float(wl[1]))
    ax.set_ylim(float(wt[0]), float(wt[1]))
    ax.set_xlabel(r"$\log_{10}(\lambda/\mathrm{\AA})$")
    ax.set_ylabel(r"$-\log_{10}\,\tau$")
    bits = []
    if seq is not None:
        bits.append(f"#{seq}")
    if n_evals is not None:
        bits.append(f"{n_evals} evals")
    if groups is not None:
        bits.append(f"{groups} bands")
    if n_empty:
        bits.append(f"{n_empty} empty")
    subtitle = "   ".join(bits)
    title = "tau-lambda binning"
    if rms is not None:
        title += f"   rms={rms:.3e}"
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""))
    ax.grid(True, color="#ddd", lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    app()
