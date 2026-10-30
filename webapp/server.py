"""Interactive Q_rad explorer — backend.

A tiny stdlib HTTP server that lets you play with tau / lambda bin edges (and
per-tau-group lambda-split flags) and see how the resulting binned-opacity table
reproduces the radiative heating rate Q_rad against the full-ODF reference.

The expensive, edge-independent work (reading the ODF, interpolating opacity onto the
atmosphere, the reference heating rates) is done ONCE at startup by
`qrad_core.precompute()` and cached; each /api/compute then re-runs only the cheap
per-edge pipeline via `qrad_core.score_binning` (assign -> sort -> split -> band-average
-> RTE -> residual, ~0.33 s). The scoring core lives in `qrad_core` so the Q_rad optimizer can share it.

Run:  uv run python webapp/server.py      (then open http://localhost:8771)
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import qrad_core as qc  # noqa: E402
import qrad_optimize as qopt  # noqa: E402

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8771"))
# Cap how many tau-groups the Q_rad optimizer may grow to. Each extra group enlarges the
# per-eval opacity arrays; on RAM-constrained hosts lower this (e.g. 5) to keep the peak in
# budget. Env-tunable so it can be changed via compose without rebuilding the image.
MAX_GROUPS = int(os.environ.get("QRAD_MAX_GROUPS", "8"))
SKIP = qc.SKIP
WINDOW = qc.WINDOW

_LOCK = threading.Lock()


def _resolve_model(req):
    """Validate the request's chosen atmosphere and return its bare filename (default when
    absent). Raises ValueError with the reason if the file isn't a usable 1D model."""
    name = qc._model_name(req.get("model") or None)
    rep = qc.validate_model_file(qc.MODELS_DIR / name)
    if not rep["ok"]:
        raise ValueError(f"model '{name}' is not usable: {rep['error']}")
    return name


def _window(req):
    """Optional (lo, hi) log10(tau_Ross) scoring window from window_lo/window_hi; None if absent
    (-> qrad_core.WINDOW). Raises if the two are given but don't span a sensible range."""
    lo, hi = req.get("window_lo"), req.get("window_hi")
    if lo is None or hi is None:
        return None
    lo, hi = float(lo), float(hi)
    if hi - lo < 0.5:
        raise ValueError("scoring window (log10 tau_Ross) must span at least 0.5; widen it")
    return (lo, hi)


def _num_opt(req, key, default):
    """Numeric optimizer option: default when absent/empty, else the explicit value. Unlike
    `value or default`, an explicit 0 survives — meaningful as "off" for staged seeding/tau
    scan, and as the strictest bar for grow_tol_rel."""
    v = req.get(key)
    return default if v in (None, "") else v


_TREES_DIR = _REPO / "trees"  # paper-claimed optimal tilings (tracked JSON + provenance README)


def _clean_md(s):
    return re.sub(r"[*`_]", "", s).strip()


def _tree_labels():
    """{stem: label} from trees/README.md's provenance table (| file | rms | provenance |).
    Missing/unparseable rows fall back to the bare stem; never raises."""
    try:
        rows = {}
        for line in (_TREES_DIR / "README.md").read_text().splitlines():
            m = re.match(r"\|\s*`([^`]+)`\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|", line)
            if m and m.group(1).endswith(".json"):
                stem = Path(m.group(1)).stem
                rows[stem] = f"{stem} — {_clean_md(m.group(2))} ({_clean_md(m.group(3))})"
        return rows
    except OSError:
        return {}


def _list_trees():
    """[{name, leaves, label}] for every valid trees/*.json, best-rms first by README order."""
    labels = _tree_labels()
    out = []
    for path in sorted(_TREES_DIR.glob("*.json")):
        try:
            tree = json.loads(path.read_text())
            leaves = qopt._count_leaves(tree["root"])
        except (OSError, ValueError, KeyError):
            continue
        out.append({"name": path.stem, "leaves": leaves, "label": labels.get(path.stem, path.stem)})
    return out


# --- Q_rad optimizer: one background job at a time, polled by the UI ---
_QOPT_LOCK = threading.Lock()
_QOPT: dict = {
    "running": False,
    "cancel": False,
    "history": [],
    "result": None,
    "error": None,
    "t0": 0.0,
    "n_evals": 0,
    "best": None,
    "rms0": None,
    "groups": 0,
    "model": "",
    "diagram": None,  # binning-diagram data of the current best (for the live top-plot preview)
    "plan": [],  # ordered stage-tag plan for the run (rendered upfront as a checklist)
    "stage": None,  # current plan stage tag (advances only on plan tags; sub-step noise ignored)
    "seed_tree": None,  # seed binning tree of the running/finished job (for the save-plot before/after)
    "_last_eval_tree": None,  # snapshot of the latest eval's tree ("start" promotes it to seed_tree)
}


def _has_custom_seed(opt, tau_edges, lambda_edges) -> bool:
    """True when the request carries its own warm-start binning: an explicit tree, a split
    list, a CLI spec (split-lambda flags, per-tau lambda, per-column tau), the per-group-lambda
    checkbox, or a custom tau/lambda grid (>2 edges -- the plain UI windows have exactly 2
    each). The staged seed would override any of those, so it must stay off for them; the CLI
    does the same (`qrad_optimize main --load-tree` passes `initial_tau_bins=None`)."""
    if opt.get("binning_tree") is not None or opt.get("splits"):
        return True
    if opt.get("split_lambda_spec") is not None or opt.get("per_group_lambda"):
        return True
    if any(
        opt.get(k) is not None
        for k in ("lambda_edges_per_tau", "lambda_per_tau_spec", "tau_per_lambda", "tau_per_lambda_spec")
    ):
        return True
    return any(e is not None and len(e) > 2 for e in (tau_edges, lambda_edges))


def _run_plan(opt, tau_edges, lambda_edges) -> list[str]:
    """Ordered stage-tag plan for an optimize run (rendered upfront as a checklist).
    General path: optional staged seed (tau groups, fine-grid lambda split),
    then grow -> polish -> topology; a custom seed (see _has_custom_seed) skips the staged steps."""
    plan = ["start"]
    if opt.get("initial_tau_bins") and not _has_custom_seed(opt, tau_edges, lambda_edges):
        if opt.get("initial_tau_scan"):
            plan.append("tau-scan")
        plan.append("staged-tau")
        plan.append("staged-lambda")
    plan += ["grow" if int(opt.get("beam_width", 3) or 3) == 1 else "beam", "blocks"]
    topo_on = opt["topo"] if opt.get("topo") is not None else opt.get("grow", True)
    if int(opt.get("beam_width", 3) or 3) >= 2 and topo_on:
        plan.append("topo")
    return plan


def _run_qrad_opt(tau_edges, lambda_edges, flags, model, opt):
    """Thread target: run the Q_rad optimizer, streaming progress into _QOPT."""

    def on_eval(n, cost, r):
        _QOPT["n_evals"] = n
        # Snapshot (deep copy) the tree of every evaluation: the optimizer polishes its live tree
        # in place after the "start" checkpoint, so a stored reference would drift away from the
        # rms0 binning it was recorded for. The "start" checkpoint (emitted right after the rms0
        # evaluation) promotes the latest snapshot to the real seed_tree; the first-eval capture
        # is only a fallback for runs that never reach "start" (e.g. budget exhausted mid-scan) —
        # with an initial tau scan the first eval is a random LHS sample, not the seed.
        if r.get("binning_tree") is not None:
            _QOPT["_last_eval_tree"] = copy.deepcopy(r["binning_tree"])
            if _QOPT.get("seed_tree") is None:
                _QOPT["seed_tree"] = copy.deepcopy(r["binning_tree"])
        _QOPT["groups"] = int(r.get("n_groups", 0))
        rms = float(r["rms"])
        if _QOPT["best"] is None or rms < _QOPT["best"]:
            _QOPT["best"] = rms
            # snapshot the current best binning's diagram (sub-bin group + boxes) — cheap, no RTE —
            # so the UI can live-preview the top plot. Assigned atomically; the poller reads it.
            bi, gte, gle = r.get("band_index"), r.get("group_tau_edges"), r.get("group_lam_edges")
            if bi is not None and gte is not None and gle is not None:
                _QOPT["diagram"] = {
                    "rms": rms,
                    "bin_group": np.asarray(bi)[SKIP:].astype(int).tolist(),
                    "group_tau_edges": np.asarray(gte).tolist(),
                    "group_lam_edges": np.asarray(gle).tolist(),
                }

    def on_progress(tag, value, groups, n):
        if tag == "start":
            _QOPT["rms0"] = float(value)
            # The "start" checkpoint is emitted immediately after the rms0 evaluation (staged
            # path) or for an identical tree (non-staged path), so the latest eval snapshot is
            # the rms0 binning: promote it over any earlier scan/sample tree.
            if _QOPT.get("_last_eval_tree") is not None:
                _QOPT["seed_tree"] = _QOPT["_last_eval_tree"]
        _QOPT["history"].append(
            {
                "tag": tag,
                "rms": float(value),
                "groups": int(groups),
                "n_evals": int(n),
                "t": round(time.perf_counter() - _QOPT["t0"], 1),
            }
        )
        # Advance the checklist stage only on plan tags; sub-step noise (tree sweeps)
        # must not move or append bullets.
        if tag in _QOPT.get("plan", []):
            _QOPT["stage"] = tag

    try:
        # A custom seed (explicit tree, split list, CLI spec, per-group lambda, custom grid -- see
        # _has_custom_seed) is the highest-priority seed; the staged seed would override it, so it
        # stays off for it -- CLI parity with qrad_optimize main (initial_tau_bins=None if loaded_tree).
        btree = opt.get("binning_tree")
        custom_seed = _has_custom_seed(opt, tau_edges, lambda_edges)
        _QOPT["result"] = qopt.optimize_qrad(
            tau_edges,
            lambda_edges,
            flags=flags,
            model=model,
            grow=opt["grow"],
            topo=(None if opt.get("topo") is None else bool(opt["topo"])),
            metric=opt["metric"],
            metric_blend=float(opt.get("metric_blend", 0.5)),
            beam_width=opt["beam_width"],
            max_seconds=opt["max_seconds"],
            max_evals=opt["max_evals"],
            max_groups=opt["max_groups"],
            min_gap_tau=opt["min_gap_tau"],
            min_gap_lam=opt["min_gap_lam"],
            grow_tol_rel=opt["grow_tol_rel"],
            window=opt["window"],
            target_rms=opt["target_rms"],
            plateau_evals=opt["plateau_evals"],
            plateau_rel=opt["plateau_rel"],
            lambda_edges_per_tau=opt["lambda_edges_per_tau"],
            lambda_per_tau_spec=opt.get("lambda_per_tau_spec"),
            tau_per_lambda=opt.get("tau_per_lambda"),
            tau_per_lambda_spec=opt.get("tau_per_lambda_spec"),
            splits=opt.get("splits"),
            per_group_lambda=bool(opt.get("per_group_lambda")),
            binning_tree=btree,
            min_opacity_delta=opt["min_opacity_delta"],
            # The staged seed is off whenever the request carries its own warm start (see
            # _has_custom_seed) -- CLI parity with qrad_optimize main (initial_tau_bins=None
            # if loaded_tree); initial_tau_scan is inert outside the staged branch, 0 for parity.
            initial_tau_bins=(None if custom_seed else (opt.get("initial_tau_bins") or None)),
            initial_tau_scan=(0 if custom_seed else int(opt.get("initial_tau_scan") or 0)),
            staged_lambda_n_keep=int(opt.get("staged_lambda_n_keep") or 3),
            seed=opt.get("seed"),
            freeze_top=bool(opt.get("freeze_top", True)),
            beam_leaves=int(opt.get("beam_leaves") or 4),
            beam_positions=(tuple(opt["beam_positions"]) if opt.get("beam_positions") else (0.35, 0.5, 0.65)),
            on_eval=on_eval,
            on_progress=on_progress,
            should_stop=lambda: _QOPT["cancel"],
        )
    except Exception as e:
        traceback.print_exc()
        _QOPT["error"] = f"{type(e).__name__}: {e}"
    finally:
        _QOPT["running"] = False


def compute(
    tau_edges,
    lambda_edges,
    split_lambda,
    model,
    lambda_edges_per_tau=None,
    tau_per_lambda=None,
    splits=None,
    binning_tree=None,
    window=None,
    min_opacity_delta=1.0,
    split_lambda_spec=None,
    lambda_per_tau_spec=None,
    tau_per_lambda_spec=None,
):
    """Run the per-edge pipeline (via qrad_core) and shape the Q_rad curves + metrics for the UI.

    `model` selects the atmosphere the binning + RTE run on (validated file under models/).
    `window` (log10 tau_Ross (lo,hi)) narrows the rms/max_abs scoring range (None -> default).
    Grouping (highest priority first): `binning_tree` (general 2D guillotine),
    then `splits` (ordered [{axis, tau, lam}] over the tau/lambda window pair),
    then `tau_per_lambda` (per-column tau), then `lambda_edges_per_tau` (per-tau-group lambda),
    else the shared-lambda + split-flag model. The raw CLI specs (`split_lambda_spec` /
    `lambda_per_tau_spec` / `tau_per_lambda_spec`, as in `tausort main`) are accepted
    alongside their list forms and forwarded to `score_binning` for normalization.
    """
    with _LOCK:
        if binning_tree is not None:
            r = qc.score_binning(
                None, None, None, model, binning_tree=binning_tree, window=window, min_opacity_delta=min_opacity_delta
            )
        elif splits is not None:
            r = qc.score_binning(
                tau_edges,
                lambda_edges,
                None,
                model,
                splits=splits,
                window=window,
                min_opacity_delta=min_opacity_delta,
            )
        elif tau_per_lambda is not None or tau_per_lambda_spec is not None:
            r = qc.score_binning(
                None,
                lambda_edges,
                None,
                model,
                tau_per_lambda=tau_per_lambda,
                tau_per_lambda_spec=tau_per_lambda_spec,
                window=window,
                min_opacity_delta=min_opacity_delta,
            )
        elif lambda_edges_per_tau is not None or lambda_per_tau_spec is not None:
            r = qc.score_binning(
                tau_edges,
                None,
                None,
                model,
                lambda_edges_per_tau=lambda_edges_per_tau,
                lambda_per_tau_spec=lambda_per_tau_spec,
                window=window,
                min_opacity_delta=min_opacity_delta,
            )
        else:
            flags = None if split_lambda_spec is not None else qc.resolve_flags(split_lambda, len(tau_edges) - 1)
            r = qc.score_binning(
                tau_edges,
                lambda_edges,
                flags,
                model,
                window=window,
                min_opacity_delta=min_opacity_delta,
                split_lambda_spec=split_lambda_spec,
            )
        inv = qc.inv_for(model)

        ltau, rho = r["ltau"], r["rho"]
        q, q_full, q_gray, resid = r["q"], r["q_full"], r["q_gray"], r["resid"]

        # sort by the tau axis, and drop the off-screen tau=0 boundary point. The display slice
        # is the UNION of the default view and the user's scoring window (each +-1 dex), so a
        # narrowed window never crops the plot below today's view.
        effwin = r["window"]
        order = np.argsort(ltau)
        lo = ltau[order]
        disp = (lo >= min(WINDOW[0], effwin[0]) - 1.0) & (lo <= max(WINDOW[1], effwin[1]) + 1.0)
        idx = order[disp]

        # binning diagram: sub-bin scatter (colored by group downstream) + group boxes
        bg = r["band_index"][SKIP:]
        out = {
            "ltau": ltau[idx].tolist(),
            "q_over_rho": (q[idx] / rho[idx]).tolist(),
            "q_full_over_rho": (q_full[idx] / rho[idx]).tolist(),
            "q_gray_over_rho": (q_gray[idx] / rho[idx]).tolist(),
            "residual": resid[idx].tolist(),
            "n_bands": r["n_bands"],
            "n_groups": r["n_groups"],
            "n_empty": r["n_empty"],
            "rms": r["rms"],
            "max_abs": r["max_abs"],
            "int_q_pct": r["int_q_pct"],
            "window": list(effwin),  # effective scoring window (log10 tau_Ros) -> UI guides
            "assigned": r["assigned"],
            "total_subbins": r["total_subbins"],
            # binning diagram (log10 lambda[A] vs -log10 tau_Ros); scatter is invariant,
            # bin_group + boxes track the current edges.
            "bin_x": inv["bin_x_all"][SKIP:].tolist(),
            "bin_y": inv["bin_y_all"][SKIP:].tolist(),
            "bin_group": bg.astype(int).tolist(),
            "group_tau_edges": r["group_tau_edges"].tolist(),
            "group_lam_edges": r["group_lam_edges"].tolist(),
            # per-band Q/ρ (signed) over the displayed depth slice — drives the 4th panel's
            # stacked-area decomposition; the band axis aligns 1:1 with (group, split) via n_splits.
            "q_per_band": (r["q_per_band"][:, idx] / rho[idx]).tolist(),
            "n_splits": int(r.get("n_splits", 3)),
        }
        # optional golden-standard reference curve (only when data/kappa_goldenS.dat exists)
        q_golden = r.get("q_golden")
        if q_golden is not None:
            out["q_golden_over_rho"] = (q_golden[idx] / rho[idx]).tolist()
        return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_download(self, data, filename):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # quiet

    def _atmosphere(self):
        """GET /api/atmosphere?model=<name> — the selected atmosphere's structure (z, rho, p, T),
        read straight from the model .dat. It's just the four columns — no ODF, no precompute, no
        RTE — so it's instant even for a model that was never binned."""
        try:
            q = parse_qs(urlparse(self.path).query)
            model = (q.get("model") or [None])[0]
            name = _resolve_model({"model": model})  # validates: 4 cols, >=2 rows, decreasing z
            data = np.atleast_2d(np.loadtxt(qc.MODELS_DIR / name))
            z, rho, pres, tem = (data[:, i].astype(float) for i in range(4))
            out = {
                "model": name,
                "n_levels": int(z.size),
                "height_mm": (z / 1e8).tolist(),  # height [Mm] (as stored, top-of-atmosphere first)
                "depth_mm": ((z[0] - z) / 1e8).tolist(),  # depth from top [Mm], increasing inward
                "rho": rho.tolist(),  # density [g/cm^3]
                "p": pres.tolist(),  # pressure [dyn/cm^2]
                "T": tem.tolist(),  # temperature [K]
            }
            self._send(200, json.dumps(out))
        except ValueError as e:
            self._send(400, json.dumps({"error": str(e)}))
        except Exception as e:
            traceback.print_exc()
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (Path(__file__).resolve().parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/init":
            self._send(
                200,
                json.dumps(
                    {
                        "default_tau_edges": [-0.63, 0.3488, 1.2275, 2.885, 7.0],
                        "default_lambda_edges": [3.0, 3.8, 5.0],
                        "default_window": [WINDOW[0], WINDOW[1]],
                        "max_groups_ceiling": MAX_GROUPS,
                        "default_model": qc.DEFAULT_MODEL,
                        "models": qc.scan_models(),
                    }
                ),
            )
        elif self.path == "/api/models":
            # "Refresh models" button: re-scan models/ and report each file (ok or why not).
            self._send(200, json.dumps({"default_model": qc.DEFAULT_MODEL, "models": qc.scan_models()}))
        elif urlparse(self.path).path == "/api/atmosphere":
            self._atmosphere()
        elif self.path == "/api/optimize_qrad_status":
            self._send(
                200,
                json.dumps(
                    {
                        "running": _QOPT["running"],
                        "n_evals": _QOPT["n_evals"],
                        "best": _QOPT["best"],
                        "rms0": _QOPT["rms0"],
                        "groups": _QOPT["groups"],
                        "elapsed": round(time.perf_counter() - _QOPT["t0"], 1) if _QOPT["t0"] else 0.0,
                        "history": _QOPT["history"][-12:],
                        "result": _QOPT["result"],
                        "error": _QOPT["error"],
                        "diagram": _QOPT["diagram"],
                        "plan": list(_QOPT.get("plan", [])),
                        "stage": _QOPT.get("stage"),
                    }
                ),
            )
        elif urlparse(self.path).path == "/api/save_plot":
            self._save_plot()
        elif urlparse(self.path).path == "/api/trees":
            self._send(200, json.dumps({"trees": _list_trees()}))
        elif urlparse(self.path).path.startswith("/api/trees/"):
            # Serve one tracked tree by stem; the resolved path must stay inside trees/.
            stem = urlparse(self.path).path[len("/api/trees/") :]
            path = (_TREES_DIR / stem).with_suffix(".json")
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved.parent != _TREES_DIR.resolve() or not resolved.is_file():
                self._send(404, json.dumps({"error": f"no such tree: {stem}"}))
            else:
                try:
                    tree = json.loads(resolved.read_text())
                    qopt._count_leaves(tree["root"])  # validate shape before serving
                except (ValueError, KeyError) as e:
                    self._send(400, json.dumps({"error": f"invalid tree file: {e}"}))
                else:
                    self._send(200, json.dumps(tree))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def _save_plot(self):
        """GET /api/save_plot — render the optimizer's before/after Q_rad PNG (seed vs best).
        Mirrors `qrad_optimize --save-plot` via `_plot_before_after`; 404 when no finished
        result is available. Query: ?model= (the seed is rebuilt from the stored request)."""
        try:
            q = parse_qs(urlparse(self.path).query)
            result = _QOPT.get("result")
            if not result or not result.get("binning_tree"):
                self._send(404, json.dumps({"error": "no finished optimization result yet"}))
                return
            seed = _QOPT.get("seed_tree")
            if seed is None:
                self._send(404, json.dumps({"error": "seed binning not recorded for this run"}))
                return
            model = (_QOPT.get("model") or (q.get("model") or [None])[0]) or None
            min_od = result.get("min_opacity_delta", None)
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            try:
                qopt._plot_before_after(seed, result["binning_tree"], tmp, model, min_od)
                data = Path(tmp).read_bytes()
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Disposition", 'attachment; filename="qrad_before_after.png"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            traceback.print_exc()
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))

    def do_POST(self):
        if self.path == "/api/optimize_qrad_cancel":
            _QOPT["cancel"] = True
            self._send(200, json.dumps({"cancelled": True}))
            return
        if self.path not in ("/api/compute", "/api/optimize_qrad", "/api/kappa_dat", "/api/npy"):
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            tau_edges = [float(x) for x in req["tau_edges"]] if "tau_edges" in req else None
            lambda_edges = [float(x) for x in req["lambda_edges"]]
            splits_req = req.get("splits") or None
            tcols_spec_early = req.get("tau_per_lambda_spec") or None
            tcols_early = req.get("tau_per_lambda") or None
            if self.path in ("/api/compute", "/api/kappa_dat", "/api/npy") and splits_req is not None:
                # Split-list mode: tau/lambda carry the outer windows (exactly 2 edges each).
                if tau_edges is None or len(tau_edges) != 2 or len(lambda_edges) != 2:
                    raise ValueError("splits mode needs exactly 2 tau edges + 2 lambda edges (the outer windows)")
            else:
                # Columns mode derives tau from per-column stacks, so tau_edges may be absent;
                # every other mode needs >= 2 tau edges.
                if tau_edges is None and tcols_early is None and tcols_spec_early is None:
                    raise ValueError("need at least 2 tau edges")
                if tau_edges is not None and len(tau_edges) < 2:
                    raise ValueError("need at least 2 tau edges")
                if len(lambda_edges) < 2:
                    raise ValueError("need at least 2 lambda edges")
            model = _resolve_model(req)
            t0 = time.perf_counter()
            if self.path == "/api/optimize_qrad":
                # Validate the request and build the optimizer options BEFORE touching _QOPT: a 400
                # from here must leave the previous run's result/history/seed_tree intact (they back
                # GET /api/save_plot) and must not clear a concurrently running job's flag.
                if _QOPT["running"]:
                    # Fast fail before the validation work; the check under the lock below is the
                    # authoritative one.
                    raise ValueError("a Q_rad optimization is already running")
                split_spec = req.get("split_lambda_spec") or None
                lpt_spec = req.get("lambda_per_tau_spec") or None
                tpl_spec = req.get("tau_per_lambda_spec") or None
                if tau_edges is None:
                    # Columns mode (validated above): the shared outer tau window is exact here
                    # -- tree_from_columns enforces that every column carries the same first/last
                    # edge -- so derive it from the first column's edge list.
                    try:
                        if tcols_early is not None:
                            first = [float(v) for v in tcols_early[0]]
                        else:
                            first = qc.parse_edge_list(tpl_spec[0])
                    except (TypeError, IndexError, KeyError, ValueError) as e:
                        raise ValueError(f"columns mode without tau_edges needs per-column edge lists: {e}") from e
                    if len(first) < 2 or first[0] >= first[-1]:
                        raise ValueError(
                            "columns mode without tau_edges needs per-column edge lists: "
                            f"column 0 needs >= 2 increasing tau edges, got {first}"
                        )
                    tau_edges = [first[0], first[-1]]
                flags = qc.resolve_flags(req.get("split_lambda") or None, len(tau_edges) - 1)
                if split_spec is not None:
                    flags = qc.parse_split_lambda_flags(split_spec)
                qc.reference(model)  # warm the chosen model's reference before threading
                metric = req.get("metric", "rms")
                if metric not in ("rms", "maxabs", "blend"):
                    raise ValueError(f"metric must be rms|maxabs|blend, got {metric!r}")
                try:
                    metric_blend = float(req.get("metric_blend", 0.5))
                except (TypeError, ValueError):
                    raise ValueError(f"metric_blend must be a number in [0, 1], got {req.get('metric_blend')!r}")
                if not 0.0 <= metric_blend <= 1.0:
                    raise ValueError(f"metric_blend must be in [0, 1], got {metric_blend!r}")
                target = req.get("target_rms")
                opt = {
                    "grow": bool(req.get("grow", True)),
                    "topo": (None if req.get("topo") is None else bool(req.get("topo"))),
                    # manual split-list warm start (box + ordered splits seed the tree)
                    "splits": req.get("splits") or None,
                    # per-column-tau warm start (re-running keeps refining the current cuts)
                    "tau_per_lambda": req.get("tau_per_lambda") or None,
                    "tau_per_lambda_spec": tpl_spec,
                    # per-group-lambda warm start (legacy + CLI spec form)
                    "lambda_edges_per_tau": req.get("lambda_edges_per_tau") or None,
                    "lambda_per_tau_spec": lpt_spec,
                    "binning_tree": req.get("binning_tree") or None,
                    # split-flag CLI spec (flags above is resolved from it); recorded on opt so
                    # the custom-seed predicate (_has_custom_seed) can see it
                    "split_lambda_spec": split_spec,
                    "metric": metric,
                    "metric_blend": metric_blend,
                    "beam_width": max(1, int(req.get("beam_width", 3) or 3)),  # 1 = greedy grow, >= 2 = beam
                    # Budget fallbacks match the CLI (`qrad_optimize main --help`):
                    # batch runs get evals, interactive runs get the clock.
                    "max_seconds": float(req.get("max_seconds", 1800.0)),
                    "max_evals": int(req.get("max_evals", 400)),
                    # user may ask for fewer than the host ceiling, never more.
                    "max_groups": max(2, min(MAX_GROUPS, int(req.get("max_groups", 8)))),
                    "initial_tau_bins": max(0, int(_num_opt(req, "initial_tau_bins", 3))),  # 0 = off
                    "initial_tau_scan": max(0, int(_num_opt(req, "initial_tau_scan", 64))),  # 0 = off
                    "staged_lambda_n_keep": max(1, int(req.get("staged_lambda_n_keep", 3) or 3)),
                    "seed": (int(req["seed"]) if req.get("seed") not in (None, "") else None),
                    "beam_leaves": max(1, int(req.get("beam_leaves", 4) or 4)),
                    "beam_positions": req.get("beam_positions") or None,
                    "per_group_lambda": bool(req.get("per_group_lambda", False)),
                    "window": _window(req),
                    "target_rms": (float(target) if target else None),
                    "plateau_evals": max(0, int(req.get("plateau_evals", 0) or 0)),
                    "plateau_rel": float(req.get("plateau_rel", 0.005) or 0.005),
                    "grow_tol_rel": float(_num_opt(req, "grow_tol_rel", 0.01)),  # 0 = strictest grow
                    "min_gap_tau": float(req.get("min_gap_tau", 0.15) or 0.15),
                    "min_gap_lam": float(req.get("min_gap_lam", 0.10) or 0.10),
                    "min_opacity_delta": float(req.get("min_opacity_delta", 1.0) or 1.0),
                }
                plan = _run_plan(opt, tau_edges, lambda_edges)
                with _QOPT_LOCK:
                    # Authoritative check: a job may have started while we validated above, and our
                    # reset must not clobber it.
                    if _QOPT["running"]:
                        raise ValueError("a Q_rad optimization is already running")
                    _QOPT.update(
                        running=True,
                        cancel=False,
                        history=[],
                        result=None,
                        error=None,
                        t0=time.perf_counter(),
                        n_evals=0,
                        best=None,
                        rms0=None,
                        groups=0,
                        model=model,
                        diagram=None,
                        plan=plan,
                        stage=None,
                        seed_tree=None,
                        _last_eval_tree=None,
                    )
                try:
                    threading.Thread(
                        target=_run_qrad_opt, args=(tau_edges, lambda_edges, flags, model, opt), daemon=True
                    ).start()
                except Exception:
                    # Clear only our own freshly-set flag (validation failures above never reach
                    # here), so a failed thread start doesn't leave the UI believing a job is running.
                    with _QOPT_LOCK:
                        _QOPT["running"] = False
                    raise
                self._send(200, json.dumps({"started": True}))
                return
            if self.path == "/api/kappa_dat":
                # Build the current binning's kappa table and stream it back as a download.
                tcols = req.get("tau_per_lambda") or None
                lpt = req.get("lambda_edges_per_tau") or None
                btree = req.get("binning_tree") or None
                tcols_spec = req.get("tau_per_lambda_spec") or None
                lpt_spec = req.get("lambda_per_tau_spec") or None
                sl_spec = req.get("split_lambda_spec") or None
                min_od = float(req.get("min_opacity_delta", 1.0) or 1.0)
                fd, tmp = tempfile.mkstemp(suffix=".dat")
                os.close(fd)
                try:
                    with _LOCK:
                        if btree is not None:
                            _w, name = qc.save_kappa_dat(
                                None, None, None, model, binning_tree=btree, path=tmp, min_opacity_delta=min_od
                            )
                        elif splits_req is not None:
                            _w, name = qc.save_kappa_dat(
                                tau_edges,
                                lambda_edges,
                                None,
                                model,
                                splits=splits_req,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        elif tcols is not None or tcols_spec is not None:
                            _w, name = qc.save_kappa_dat(
                                None,
                                lambda_edges,
                                None,
                                model,
                                tau_per_lambda=tcols,
                                tau_per_lambda_spec=tcols_spec,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        elif lpt is not None or lpt_spec is not None:
                            _w, name = qc.save_kappa_dat(
                                tau_edges,
                                None,
                                None,
                                model,
                                lambda_edges_per_tau=lpt,
                                lambda_per_tau_spec=lpt_spec,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        else:
                            flags = (
                                None
                                if sl_spec is not None
                                else qc.resolve_flags(req.get("split_lambda") or None, len(tau_edges) - 1)
                            )
                            _w, name = qc.save_kappa_dat(
                                tau_edges,
                                lambda_edges,
                                flags,
                                model,
                                path=tmp,
                                min_opacity_delta=min_od,
                                split_lambda_spec=sl_spec,
                            )
                        data = Path(tmp).read_bytes()
                finally:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                self._send_download(data, name)
                return
            if self.path == "/api/npy":
                # Build the current binning's .npy opacity table (as tausort main
                # --tau-bin-output writes it) and stream it back as a download.
                tcols = req.get("tau_per_lambda") or None
                lpt = req.get("lambda_edges_per_tau") or None
                btree = req.get("binning_tree") or None
                tcols_spec = req.get("tau_per_lambda_spec") or None
                lpt_spec = req.get("lambda_per_tau_spec") or None
                sl_spec = req.get("split_lambda_spec") or None
                min_od = float(req.get("min_opacity_delta", 1.0) or 1.0)
                fd, tmp = tempfile.mkstemp(suffix=".npy")
                os.close(fd)
                try:
                    with _LOCK:
                        if btree is not None:
                            _w, name = qc.save_npy(
                                None, None, None, model, binning_tree=btree, path=tmp, min_opacity_delta=min_od
                            )
                        elif splits_req is not None:
                            _w, name = qc.save_npy(
                                tau_edges,
                                lambda_edges,
                                None,
                                model,
                                splits=splits_req,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        elif tcols is not None or tcols_spec is not None:
                            _w, name = qc.save_npy(
                                None,
                                lambda_edges,
                                None,
                                model,
                                tau_per_lambda=tcols,
                                tau_per_lambda_spec=tcols_spec,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        elif lpt is not None or lpt_spec is not None:
                            _w, name = qc.save_npy(
                                tau_edges,
                                None,
                                None,
                                model,
                                lambda_edges_per_tau=lpt,
                                lambda_per_tau_spec=lpt_spec,
                                path=tmp,
                                min_opacity_delta=min_od,
                            )
                        else:
                            flags = (
                                None
                                if sl_spec is not None
                                else qc.resolve_flags(req.get("split_lambda") or None, len(tau_edges) - 1)
                            )
                            _w, name = qc.save_npy(
                                tau_edges,
                                lambda_edges,
                                flags,
                                model,
                                path=tmp,
                                min_opacity_delta=min_od,
                                split_lambda_spec=sl_spec,
                            )
                        data = Path(tmp).read_bytes()
                finally:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                self._send_download(data, name)
                return
            tcols = req.get("tau_per_lambda") or None
            split_lambda = req.get("split_lambda") or None
            lpt = req.get("lambda_edges_per_tau") or None
            btree = req.get("binning_tree") or None
            out = compute(
                tau_edges,
                lambda_edges,
                split_lambda,
                model,
                lambda_edges_per_tau=lpt,
                tau_per_lambda=tcols,
                splits=splits_req,
                binning_tree=btree,
                window=_window(req),
                min_opacity_delta=float(req.get("min_opacity_delta", 1.0) or 1.0),
                split_lambda_spec=req.get("split_lambda_spec") or None,
                lambda_per_tau_spec=req.get("lambda_per_tau_spec") or None,
                tau_per_lambda_spec=req.get("tau_per_lambda_spec") or None,
            )
            out["elapsed"] = round(time.perf_counter() - t0, 2)
            self._send(200, json.dumps(out))
        except Exception as e:
            traceback.print_exc()
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))


def main():
    print("[startup] precomputing invariants (reads the ODF; ~10-30s)...")
    try:
        qc.require_data_files()
    except qc.MissingDataError as e:
        print(f"[startup] cannot start: {e}")
        raise SystemExit(1)
    qc.precompute()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[ready] Q_rad explorer at http://localhost:{PORT}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
