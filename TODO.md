# Web Interface Review (`webapp/server.py`, `webapp/index.html`)

## 1. High-Impact Functional Bugs

- [x] **Pass `binning_tree` and `per_group_lambda` to `qopt.optimize_qrad`** (`webapp/server.py:187-222`):
  `opt["binning_tree"]` (line 576) and `opt["per_group_lambda"]` (line 591) are parsed in `do_POST` but never forwarded in `_run_qrad_opt`. Uploading a tree (`Upload tree…`), selecting from `Best trees…`, or re-optimizing an existing tree never warm-starts from `BINNING_TREE`, and `#qv_pgl` (`per-group-λ seed`) is a no-op.
- [x] **Fix falsy `or` fallbacks on numeric optimizer parameters** (`webapp/server.py:585-586, 596`):
  `int(req.get("initial_tau_bins", 3) or 3)`, `int(req.get("initial_tau_scan", 64) or 64)`, and `float(req.get("grow_tol_rel", 0.01) or 0.01)` coerce explicit `0` (`0 = off`) back to `3`, `64`, and `0.01`, preventing users from disabling staged seeding, LHS tau-scan, or grow tolerance in the UI.
- [x] **Skip staged seeding when warm-starting from an explicit tree / custom seed** (`webapp/server.py:134, 585`, `webapp/index.html:561, 604`, `qrad_optimize.py:1635-1673`):
  Because `initial_tau_bins` defaults to `3`, `staged = initial_tau_bins is not None` is always `True` in webapp runs and overwrites `btree` (`binning_tree`, `SPLITS`, or `#clibin`) with `scan_tau_seeds` / `staged_seed_tree`. Match the CLI (`--load-tree` sets `initial_tau_bins=None`, `initial_tau_scan=0`) when a warm-start tree or custom seed is active.
- [x] **Check `r.ok` on `POST /api/optimize_qrad` in `qoptStart`** (`webapp/index.html:593-599`):
  `fetch('/api/optimize_qrad')` does not check `if (!r.ok) throw new Error(d.error || 'server error')`. On HTTP 400, the UI ignores `d.error`, starts the progress bar and poller, and then silently stops on the next poll with `#qstatus` stuck at `"starting Q_rad optimization…"`.
- [x] **Preserve split order and subtrees in `moveSplitAt`** (`webapp/index.html:1251-1255, 1267, 1306`):
  - In `SPLITS` mode, `SPLITS.splice(found.index, 1)` on pickup and `SPLITS.push(...)` on drop moves split `i` to the end of the ordered guillotine list, altering the hierarchy of subsequent splits.
  - In `BINNING_TREE` mode, picking up an internal node deletes `parent.lo` and `parent.hi` (`parent.leaf = true`), destroying any child cuts beneath that node.
- [x] **Record the actual `rms0` seed tree for `GET /api/save_plot`** (`webapp/server.py:151-153`):
  `_QOPT["seed_tree"]` captures the first `on_eval` call. When `initial_tau_scan > 0`, the first evaluation is the 1st random LHS sample in `scan_tau_seeds` rather than the user's seed or the `rms0` checkpoint, so the `"before"` curve in `qrad_before_after.png` does not match `rms0`.

## 2. Secondary Logic & Backend Issues

- [x] **Run initial `compute()` when reloading during an active optimization** (`webapp/index.html:437-440, 842-843`):
  When `s.running` is true in `init()`, returning before `compute()` leaves `LAST = null`, keeping `#chart` blank for the entire run and making `liveBinning(d.diagram)` a no-op.
- [x] **Align `downloadKappa` and `downloadNpy` precedence with `compute()`** (`webapp/index.html:702-710, 737-745`):
  Use `else if (cli.cli)` after `if (BINNING_TREE)` so filled `#clibin` inputs do not mutate `body` when `BINNING_TREE` is active.
- [x] **Handle plot split edits when `#clibin` is populated** (`webapp/index.html:496-505, 1044-1047`):
  When `#clibin` has text and `BINNING_TREE` is null, adding/moving/removing splits on the plot updates `SPLITS` and calls `compute()`, which silently drops `body.splits` in favor of `cli.body`.
- [x] **Call `applySizes()` in `#size_reset` click handler** (`webapp/index.html:1514-1518`):
  Resetting `Plot sizes` updates input values in the DOM but does not resize the Plotly charts or update `localStorage.plotSizes`.
- [x] **Validate `/api/optimize_qrad` inputs before resetting `_QOPT`** (`webapp/server.py:536-607`):
  `_QOPT.update(result=None, history=[], seed_tree=None, ...)` runs before validating `metric`, `_window(req)`, and `split_lambda_spec`, so a 400 error wipes the previous run's result and breaks `/api/save_plot`.
- [x] **Add a 404/204 fallback to `Handler.do_GET`** (`webapp/server.py:400-464`):
  Unmatched GET paths (such as `/favicon.ico`) return from `do_GET` without sending a response, causing `net::ERR_EMPTY_RESPONSE`.
- [x] **Guard `len(tau_edges)` when `tau_edges` is `None` in `/api/optimize_qrad`** (`webapp/server.py:524, 557`):
  Line 524 allows `tau_edges is None` in columns mode (`tau_per_lambda` / `tau_per_lambda_spec`), but line 557 calls `len(tau_edges) - 1`, raising `TypeError`.

## 3. Visual, CSS & Layout Defects

- [x] **Fix `.adv-grid` label cramping and checkbox overflow** (`webapp/index.html:21, 96-98, 183-200`):
  - `.controls` (`274px` inner width) with a 2-column `.adv-grid` and `width: 98px` inputs leaves only `28px` per label, causing almost every label to wrap across lines.
  - `.adv-grid input` matches `<input type="checkbox" id="qv_pgl">`, giving the checkbox `width: 98px` and pushing `"per-group-λ seed"` outside `.controls`. Scope fixed widths to `input[type=number], input[type=text], select`.
- [x] **Style `<label class="secondary" for="uptree">` as a button** (`webapp/index.html:64-67, 232`):
  Button layout (`padding`, `border-radius`, `text-align`) is on `button` and colors are on `button.secondary`, so `<label class="secondary">Upload tree…</label>` renders as unstyled plain text.
- [x] **Compact `#qv_topo` select inside `#qvars`** (`webapp/index.html:29-32, 49, 163-170`):
  Global `select { width: 100%; padding: 8px 10px; }` makes `#qv_topo` full-width and oversized next to the `grow N` checkbox.
- [x] **Disable `#dlplot` until an optimization result exists and route errors to `#qstatus`** (`webapp/index.html:175-177, 678-690`):
  `↓ Before/after plot (.png)` is enabled before any run finishes and reports errors in `#status` (below `Compute Q_rad`) instead of `#qstatus`.
