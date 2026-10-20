"""Q_rad scoring core — shared by the webapp and the Q_rad optimizer.

Holds the edge-INDEPENDENT precompute (reading the ODF, interpolating opacity onto
the atmosphere, the Rosseland tau profile, tau at tau_lambda=1, and the full-ODF /
gray reference heating rates) and a `score_binning()` that maps a binning (tau edges,
lambda edges, per-tau-group split flags, model) to the resulting Q_rad and its
residual against the full-ODF reference.

The atmosphere is selectable: any validated 1D model under `models/` (see
`scan_models` / `validate_model_file`). Per-model invariants and reference curves are
cached (`inv_for` / `reference`, keyed by filename), so the first use of a model pays
the ~10-30 s precompute and later `score_binning()` calls only re-run the cheap
per-edge pipeline (assign -> sort -> split -> band-average -> RTE -> residual,
~0.33 s per evaluation here). That cost is *not* a transfer-solve cost: 95% of it is
the band averaging over the ODF sub-bins and 2% the transfer solve, and it grows
with the number of concurrent searches (measured in `runs_atm5g/costmodel/`). `None`
selects `DEFAULT_MODEL` (G2_1D.dat).

This is the exact pipeline the webapp used to inline in `compute()`; it lives here so
both `webapp/server.py` and `qrad_optimize.py` can call it without an HTTP layer.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO))

import qrad_optimize  # noqa: E402  # tree_from_lpt: per-tau-lambda -> guillotine tree (runtime-only; qrad_optimize imports us too)
import tausort as ts  # noqa: E402
from kappa_band_reader import read_kappa_4_band_comparison  # noqa: E402
from rte import Solver, compute_tau  # noqa: E402

# --- physical constant + interpolation helper (same as compare_Qrad_from_kappa) ---
_cvac = 3.0e10
_h = 2.0 * np.pi * 1.0546e-27
_kB = 1.3807e-16
_SBC = (2 * np.pi**5 * _kB**4) / (15 * _cvac**2 * _h**3)

DZ = 1.0e6  # atmosphere grid spacing [cm] (uniform; matches models/G2_1D.dat) for the int-Q weight
NMU = 4
WINDOW = (-5.0, 3.0)  # log10(tau_ross) window for the rms metric
SKIP = 1440  # first N (far-UV) sub-bins skipped in the binning-diagram scatter

MODELS_DIR = _REPO / "models"  # 1D atmospheres live here (ASCII: z rho p T, one row per depth)
# Large runtime inputs (the ODF, the continuum opacities, and the data/ reference tables). They
# ship outside the repo/image, so TAUSORT_DATA_DIR relocates them; unset -> the repo root, i.e.
# the in-tree layout (what tausort.py main and the local dev server use).
DATA_DIR = Path(os.environ.get("TAUSORT_DATA_DIR") or _REPO)
DEFAULT_MODEL = "G2_1D.dat"  # the model used when a caller doesn't pick one


class MissingDataError(FileNotFoundError):
    """A gitignored large runtime input is absent from DATA_DIR (fresh clone)."""


def check_data_files() -> list[str]:
    """Names of the gitignored runtime inputs required by precompute()/reference(). Missing = absent from DATA_DIR."""
    need = [
        "ODF_format.npy|ODF_nc_format.nc",  # either ODF source works
        "continuumabs.dat|continuumabs.npy",  # either continuum source works
        str(Path("data") / "kappa_grey.dat"),
        str(Path("data") / "kappa_fullodf.dat"),
    ]
    missing = []
    for entry in need:
        if not any((DATA_DIR / alt).exists() for alt in entry.split("|")):
            missing.append(entry)
    return missing


def require_data_files() -> None:
    """Fail fast with a copy-pasteable message when a fresh clone lacks the gitignored inputs."""
    missing = check_data_files()
    if not missing:
        return
    raise MissingDataError(
        "missing data files under "
        + str(DATA_DIR)
        + ": "
        + ", ".join(missing)
        + " — copy them from a working checkout (they are gitignored, see README 'Data files')"
        + (" or set TAUSORT_DATA_DIR" if DATA_DIR == _REPO else "")
        + "."
    )


# Per-model caches. Each model's edge-independent invariants (INV) and reference Q_rad
# curves (REF) are computed once (precompute is ~10-30 s) and reused. Keyed by bare filename.
_INV_CACHE: dict[str, dict] = {}
_REF_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()  # serialize the (expensive, memory-heavy) cache fills


def _model_name(model) -> str:
    """Normalize a model selector to a bare filename under models/ (None -> the default)."""
    if model is None or model == "":
        return DEFAULT_MODEL
    return Path(model).name


# --- model-file discovery + validation ------------------------------------------
def validate_model_file(path) -> dict:
    """Check that `path` is a usable 1D atmosphere and report exactly what's wrong.

    A usable model is an ASCII table with 4 columns (z, rho, pressure, temperature),
    at least 2 rows, and a strictly monotonically DECREASING height column z (top of
    the atmosphere first). Returns a dict: {name, ok, error, n_rows, n_cols}. `error`
    is None when ok, else a human-readable one-liner naming the first problem found.
    """
    path = Path(path)
    info: dict = {"name": path.name, "ok": False, "error": None, "n_rows": None, "n_cols": None}
    try:
        data = np.loadtxt(path)
    except Exception as e:  # non-numeric, ragged rows, unreadable, etc.
        info["error"] = f"not readable as a numeric table ({type(e).__name__}: {e})"
        return info
    data = np.atleast_2d(data)
    n_rows, n_cols = int(data.shape[0]), int(data.shape[1])
    info["n_rows"], info["n_cols"] = n_rows, n_cols
    if n_cols != 4:
        info["error"] = f"{n_cols} columns, need 4 (z, rho, pressure, temp)"
        return info
    if n_rows < 2:
        info["error"] = f"{n_rows} row(s), need >= 2"
        return info
    z = data[:, 0]
    dz = np.diff(z)
    if not np.all(dz < 0):
        i = int(np.argmax(dz >= 0))  # first non-decreasing step (dz[i] between rows i and i+1)
        info["error"] = f"z (col 1) not strictly decreasing: row {i + 1} z={z[i + 1]:.6g} >= row {i} z={z[i]:.6g}"
        return info
    info["ok"] = True
    return info


def scan_models() -> list[dict]:
    """Validate every file in models/. Returns per-file reports sorted by name (see
    `validate_model_file`). Directories and dot-files are skipped; everything else is
    reported (ok or not) so a bad file surfaces with its reason."""
    reports = []
    if MODELS_DIR.is_dir():
        for p in sorted(MODELS_DIR.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                reports.append(validate_model_file(p))
    return reports


def valid_model_names() -> list[str]:
    """Names of the models under models/ that pass validation (selectable atmospheres)."""
    return [r["name"] for r in scan_models() if r["ok"]]


def resolve_flags(split_lambda, n_tau: int) -> list[bool]:
    """Per-tau-group lambda-split flags. Falls back to all-True (uniform split) when
    `split_lambda` is missing or the wrong length; with one lambda cell it's a no-op."""
    if split_lambda is not None and len(split_lambda) == n_tau:
        return [bool(b) for b in split_lambda]
    return [True] * n_tau


def parse_edge_list(spec: str) -> list[float]:
    """Parse one comma/space-separated strictly-increasing edge list (>= 2 values)."""
    edges = [float(t) for t in spec.replace(",", " ").split() if t]
    if len(edges) < 2:
        raise ValueError(f"edge list '{spec}' needs >= 2 edges")
    if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
        raise ValueError(f"edge list '{spec}' must be strictly increasing")
    return edges


def parse_split_lambda_flags(spec: str) -> list[bool]:
    """Parse a CLI --split-lambda spec (0/1 string or comma/space-separated booleans)."""
    s = spec.strip()
    if not s:
        return []
    tokens = s.replace(",", " ").split() if ("," in s or " " in s or "\t" in s) else list(s)
    truthy = {"1", "t", "true", "y", "yes"}
    falsy = {"0", "f", "false", "n", "no"}
    out: list[bool] = []
    for tok in tokens:
        low = tok.lower()
        if low in truthy:
            out.append(True)
        elif low in falsy:
            out.append(False)
        else:
            raise ValueError(f"--split-lambda: cannot parse '{tok}' as a boolean")
    return out


def _bilin_interp(dat, x, y):
    nx, ny = dat.shape
    x = np.clip(x, 0, nx - 2)
    y = np.clip(y, 0, ny - 2)
    wx, wy = x % 1.0, y % 1.0
    xi, yi = np.asarray(x, dtype=int), np.asarray(y, dtype=int)
    return (
        (1 - wx) * (1 - wy) * dat[xi, yi]
        + wx * (1 - wy) * dat[xi + 1, yi]
        + (1 - wx) * wy * dat[xi, yi + 1]
        + wx * wy * dat[xi + 1, yi + 1]
    )


def _atm_rt(inv):
    """A model atmosphere in the orientation the RTE wants.

    Returns (z, rho, pre, tem) top-of-atmosphere first. The models are top-first but store z
    as height (descending), while `compute_tau`/`Solver` want z increasing into the atmosphere
    (tau=0 at index 0), so z = depth-from-top = atm.z[0] - atm.z; rho/p/T are in file order.
    """
    atm = inv["atm"]
    return atm.z[0] - atm.z, atm.rho, atm.p, atm.T


def _qrad_from_table(inv, kap_tab, b_tab, ttab, ptab):
    """Q_rad(z) on `inv`'s atmosphere, mirroring compare_Qrad's Q_from_kappa.

    kap_tab: [nband, nT, np] ln(kappa); b_tab: [nband, nT] ln(B); ttab/ptab log10.
    Empty (all-NaN) bands are dropped before the RTE solve; non-finite ln(B) -> B=0.

    Returns (q_summed, k_z, q_per_band):
      - q_summed:   [nz] net Q summed over bands (the score/plot curve).
      - k_z:        [n_kept, nz] kappa interpolated onto the atmosphere (kept bands only).
      - q_per_band: [nband, nz] signed Q per band per depth, empty bands = 0 (so the band
                    axis still aligns 1:1 with `members` and the band -> (group, split) map).
    """
    z, rho, pre, tem = _atm_rt(inv)
    n_bands = kap_tab.shape[0]
    keep = ~np.isnan(kap_tab).all(axis=(1, 2))
    keep_idx = np.where(keep)[0]
    kap_tab = kap_tab[keep]
    b_tab = np.where(np.isfinite(b_tab[keep]), b_tab[keep], -700.0)
    nz = z.size

    # Edge-independent interp indices (fix #1): precomputed in precompute() from the
    # atmosphere + ODF grids. Reused only when the caller's tables live on those same
    # grids (the per-binning score path); reference .dat tables (gray/full/golden)
    # carry their own T/p grids, so they fall back to computing inline — identical
    # values either way.
    lt = inv.get("lt")
    lp = inv.get("lp")
    odf = inv.get("odf")
    if (
        lt is None
        or lp is None
        or odf is None
        or lt.shape != tem.shape
        or lp.shape != pre.shape
        or not (np.shape(ttab) == np.shape(odf.T) and np.array_equal(np.asarray(ttab), np.asarray(odf.T)))
        or not (np.shape(ptab) == np.shape(odf.P) and np.array_equal(np.asarray(ptab), np.asarray(odf.P)))
    ):
        lt = np.interp(np.log10(tem), ttab, np.arange(ttab.size))
        lp = np.interp(np.log10(pre), ptab, np.arange(ptab.size))
    lt = np.asarray(lt, dtype=np.float64)
    lp = np.asarray(lp, dtype=np.float64)
    ttab = np.asarray(ttab, dtype=np.float64)
    ltem = np.log10(tem)
    # Vectorized over bands (all [nband, nz] at once — one pass, no per-band
    # temporaries). Same linear/bilinear weights as np.interp/_bilin_interp.
    ti = np.searchsorted(ttab, ltem) - 1
    ti = np.clip(ti, 0, ttab.size - 2)
    tf = (ltem - ttab[ti]) / (ttab[ti + 1] - ttab[ti])
    b_z = np.exp((1.0 - tf)[np.newaxis, :] * b_tab[:, ti] + tf[np.newaxis, :] * b_tab[:, ti + 1])
    xi = np.clip(lt, 0, kap_tab.shape[1] - 2)
    yi = np.clip(lp, 0, kap_tab.shape[2] - 2)
    x0 = xi.astype(int)
    y0 = yi.astype(int)
    fx = xi - x0
    fy = yi - y0
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    K = kap_tab
    k_z = np.exp(
        w00[np.newaxis, :] * K[:, x0, y0]
        + w10[np.newaxis, :] * K[:, x0 + 1, y0]
        + w01[np.newaxis, :] * K[:, x0, y0 + 1]
        + w11[np.newaxis, :] * K[:, x0 + 1, y0 + 1]
    )
    rt = Solver(z=z, rho=rho, kappa=k_z, S=b_z, nmu=NMU)
    rt.solve_rte()
    q_kept = rt.get_Q()  # [n_kept, nz] signed Q per kept band per depth
    q_per_band = np.zeros((n_bands, nz))
    q_per_band[keep_idx] = q_kept
    return q_per_band.sum(axis=0), k_z, q_per_band


def reference(model=None):
    """Compute (once, per model) the gray/full-ODF (and optional goldenS) Q_rad references
    and the log10(tau) axis on the chosen atmosphere. Cached in `_REF_CACHE[name]`."""
    name = _model_name(model)
    if name in _REF_CACHE:
        return _REF_CACHE[name]
    inv = inv_for(name)
    with _CACHE_LOCK:
        if name in _REF_CACHE:  # filled while we waited for the lock
            return _REF_CACHE[name]
        z, rho, _pre, _tem = _atm_rt(inv)

        # gray reference -> tau axis
        g = read_kappa_4_band_comparison(str(DATA_DIR / "data" / "kappa_grey.dat"))
        q_gray, k_gray, _ = _qrad_from_table(
            inv,
            np.asarray(g.kap_mean),
            np.asarray(g.B_band, dtype=np.float64),
            np.asarray(g.tab_T),
            np.asarray(g.tab_p),
        )
        tau_ref = np.maximum(compute_tau(z, k_gray, rho)[0], 1e-20)
        ltau = np.log10(tau_ref)

        # full-ODF reference (the residual baseline)
        f = read_kappa_4_band_comparison(str(DATA_DIR / "data" / "kappa_fullodf.dat"))
        q_full, _, _ = _qrad_from_table(
            inv,
            np.asarray(f.kap_mean),
            np.asarray(f.B_band, dtype=np.float64),
            np.asarray(f.tab_T),
            np.asarray(f.tab_p),
        )

        # optional "golden standard" reference table, plotted when data/kappa_goldenS.dat is present.
        q_golden = None
        golden_path = DATA_DIR / "data" / "kappa_goldenS.dat"
        if golden_path.exists():
            gd = read_kappa_4_band_comparison(str(golden_path))
            q_golden, _, _ = _qrad_from_table(
                inv,
                np.asarray(gd.kap_mean),
                np.asarray(gd.B_band, dtype=np.float64),
                np.asarray(gd.tab_T),
                np.asarray(gd.tab_p),
            )

        ref = dict(ltau=ltau, q_full=q_full, q_gray=q_gray, q_golden=q_golden, rho=rho)
        _REF_CACHE[name] = ref
    return ref


def inv_for(model=None) -> dict:
    """Return the cached edge-independent invariants for a model, computing them on first use."""
    name = _model_name(model)
    if name not in _INV_CACHE:
        precompute(name)
    return _INV_CACHE[name]


def precompute(model=None) -> dict:
    """Edge-independent setup for a model: mirror the front of tausort.main once and cache it.

    Reads the chosen atmosphere (models/<name>) and the ODF, interpolates opacity onto that
    atmosphere, and derives the Rosseland tau profile, tau at tau_lambda=1, and the binning-diagram
    coordinates. Cached in `_INV_CACHE[name]`; also warms that model's reference()."""
    name = _model_name(model)
    if name in _INV_CACHE:
        return _INV_CACHE[name]
    require_data_files()  # fresh clone without the gitignored inputs -> one clear error, not a mid-load traceback
    with _CACHE_LOCK:
        if name in _INV_CACHE:  # filled while we waited for the lock
            return _INV_CACHE[name]
        t0 = time.perf_counter()
        atm = ts.read_atmospheric_model(MODELS_DIR / name)
        npy = DATA_DIR / "ODF_format.npy"
        odf = ts.read_odf_npy(npy) if npy.exists() else ts.read_odf_netcdf(DATA_DIR / "ODF_nc_format.nc")
        cont = ts.read_continuum_data(DATA_DIR / "continuumabs.dat", odf.nbins, odf.nt, odf.np)
        # Upcast to float64 (only ~16 MB) so the tau integration / Rosseland-mean reference /
        # RTE path stays float64 even when the ODF+continuum are stored as float32 — cumulative
        # sums there are precision-sensitive. The big float32 win is in the band-averaging path
        # (calculate_tau_bin_opacities), which reads odf.ODF/cont directly and accumulates in float64.
        interpolated_opacity = np.asarray(ts.interpolate_kappa_to_atmosphere(odf, cont, atm), dtype=np.float64)
        kappa_on_atm, wl_centers = ts.calculate_reference_opacities_from_custom_tp_grid(
            atm, interpolated_opacity, odf.wavelength_grid, odf.subbin, odf.nbins, odf.nsubbins, kind="rosseland"
        )
        tau_ross = ts.compute_tau_rosseland(atm, kappa_on_atm)
        h_idx, _hh = ts.get_depth_at_tau_values_from_full_opacity(
            atm, interpolated_opacity, wl_centers, tau_values=[0.1, 1.0]
        )
        max_height_idx = int(np.max(h_idx[:, 1]))
        tau_at_lam1 = tau_ross[h_idx[:, -1]]

        # binning-diagram coordinates (edge-independent): per sub-bin log10 lambda[A]
        # and -log10 tau_Ros(tau_lambda=1), matching plot_tau_rosselend_at_tau_lambda_one.
        bin_x_all = np.log10(np.asarray(wl_centers) * 1e8)
        bin_y_all = -np.log10(np.clip(tau_at_lam1, 1e-300, None))

        # Edge-independent band-average tables (fix #1): the sub-bin geometry
        # (widths/centers), the wavelength-bin per sub-bin, the Planck tables on the
        # ODF T grid, and the linear pressure grid depend only on the ODF — never on
        # the tree edges — so they are built once here and reused by every
        # score_binning eval via calculate_tau_bin_opacities(..., pre=...).
        band_pre = ts.band_average_precompute(odf)

        # Sub-major opacity layout (opt-4): the band-average loop gathers, per
        # (T, band), that band's member sub-bins over all pressures. odf.ODF is
        # (nt, np, nbins, nsubbins) C-order, so one member's pressure column is
        # strided 16 KB apart (one 64 B cache line per float — 16x read
        # amplification). The transpose below is (n_sub, nt*np) C-order: each
        # member's full (T, p) plane is one contiguous row, so the per-(T, band)
        # gather reads contiguous rows. Built once per model (~0.8 s, +0.8 GB);
        # the continuum (59 MB) gets the same treatment (+59 MB).
        odf_submajor = np.ascontiguousarray(odf.ODF.reshape(odf.nt * odf.np, -1).T)
        cont_submajor = np.ascontiguousarray(np.asarray(cont.kappa_abs).reshape(odf.nt * odf.np, -1).T)
        # Kappa-total (opt-5): line + continuum folded once per model. The band
        # loop then gathers each member's (T, p) row with a single row-take (no
        # per-(T, band) add). Same values the loop's gather+add computes.
        # Floored once here (max(kappa, 1e-30/1e-300 by dtype), the harmonic-mean
        # guard) so the hot loop skips its clip pass; the measured min over the
        # real tables is ~1e-8, so the floor is a no-op on values, guard only.
        kappa_total = odf_submajor + cont_submajor[np.asarray(band_pre["bin_of_subbin"])]
        np.clip(kappa_total, 1.0e-30 if odf.ODF.dtype == np.float32 else 1.0e-300, None, out=kappa_total)
        # Edge-independent RTE-interp grids (fix #1): _qrad_from_table interpolates the
        # per-binning ln(kappa)/ln(B) tables (on the ODF log10 T/p grids) onto the
        # atmosphere via lt/lp index arrays that depend only on the model atmosphere +
        # ODF grids — not on the binning. Hoisted here so each eval skips them.
        pre_p, tem = atm.p, atm.T
        ttab = np.asarray(odf.T)
        ptab = np.asarray(odf.P)
        lt = np.interp(np.log10(tem), ttab, np.arange(ttab.size))
        lp = np.interp(np.log10(pre_p), ptab, np.arange(ptab.size))

        inv = dict(
            model=name,
            atm=atm,
            odf=odf,
            cont=cont,
            interpolated_opacity=interpolated_opacity,
            tau_ross=tau_ross,
            wl_centers=wl_centers,
            max_height_idx=max_height_idx,
            tau_at_lam1=tau_at_lam1,
            bin_x_all=bin_x_all,
            bin_y_all=bin_y_all,
            n_subbins=len(wl_centers),
            band_pre=band_pre,
            odf_submajor=odf_submajor,
            cont_submajor=cont_submajor,
            kappa_total=kappa_total,
            lt=lt,
            lp=lp,
        )
        _INV_CACHE[name] = inv
        print(
            f"[precompute] {name} ready in {time.perf_counter() - t0:.1f}s (odf {odf.nt}x{odf.np}, {len(wl_centers)} sub-bins)"
        )
    reference(name)  # warm the model's gray/full/golden reference + tau axis (outside the lock)
    return inv


def score_binning(
    tau_edges,
    lambda_edges,
    flags,
    model=None,
    *,
    n_splits=3,
    lambda_edges_per_tau=None,
    tau_per_lambda=None,
    splits=None,
    binning_tree=None,
    window=None,
    min_opacity_delta=1.0,
    smooth_window=15,
    split_mode="fitted",
    rank_mode="weighted",
    split_lambda_spec=None,
    lambda_per_tau_spec=None,
    tau_per_lambda_spec=None,
) -> dict:
    """Map a binning to Q_rad + residual metrics against the full-ODF reference.

    `model` selects the atmosphere the binning + RTE run on (a bare filename under models/;
    None -> DEFAULT_MODEL). It is precomputed on first use. Grouping modes (highest priority first):
      - general 2D guillotine: pass `binning_tree` (a {window_tau, window_lam, root} tree); the
        other edge args are ignored. Any rectangular tiling (see `build_group_specs_tree`).
      - split list: pass `splits` (ordered [{axis, tau, lam}]) plus the `tau_edges`/
        `lambda_edges` outer windows (each exactly 2 edges); built via
        `qrad_optimize.tree_from_splits`.
      - columns: pass `tau_per_lambda` (one tau-edge list per lambda column; independent
        counts allowed, shared outer tau window).
      - per-tau-group lambda: pass `lambda_edges_per_tau` (one lambda-edge list per tau group).
      - shared lambda + flags (default): `flags` resolved (one bool per tau group).
    CLI parity: the raw CLI specs may be passed instead — `split_lambda_spec` (0/1 string),
    `lambda_per_tau_spec` / `tau_per_lambda_spec` (lists of comma-separated edge strings,
    as in `tausort main --lambda-per-tau/--tau-per-lambda`). They normalize to the
    list forms above; passing both a spec and its list form is an error.

    Returns raw full-length arrays (`q`, `resid`, `ltau`, `rho`, `q_full`, `q_gray`) plus
    scalar metrics and the descriptor/membership the binning diagram needs.
    """
    if split_lambda_spec is not None:
        if flags is not None:
            raise ValueError("pass split_lambda_spec or flags, not both")
        flags = parse_split_lambda_flags(split_lambda_spec)
    if lambda_per_tau_spec is not None:
        if lambda_edges_per_tau is not None:
            raise ValueError("pass lambda_per_tau_spec or lambda_edges_per_tau, not both")
        lambda_edges_per_tau = [parse_edge_list(s) for s in lambda_per_tau_spec]
    if tau_per_lambda_spec is not None:
        if tau_per_lambda is not None:
            raise ValueError("pass tau_per_lambda_spec or tau_per_lambda, not both")
        tau_per_lambda = [parse_edge_list(s) for s in tau_per_lambda_spec]
    inv = inv_for(model)
    odf, cont, atm = inv["odf"], inv["cont"], inv["atm"]
    ref = reference(model)
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))

    # Normalize every input mode into a guillotine tree so the tree path is the single grouping
    # implementation. Precedence: explicit `binning_tree` > splits > columns > per-tau-lambda > shared-flags.
    tree = binning_tree
    if tree is None:
        if splits is not None:
            tw2 = [float(tau_edges[0]), float(tau_edges[1])]
            lw2 = [float(lambda_edges[0]), float(lambda_edges[1])]
            tree = qrad_optimize.tree_from_splits(tw2, lw2, splits)
        elif tau_per_lambda is not None:
            tree = qrad_optimize.tree_from_columns(list(lambda_edges), [list(x) for x in tau_per_lambda])
        elif lambda_edges_per_tau is not None:
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), [list(x) for x in lambda_edges_per_tau])
        else:
            lpt = [list(lambda_edges) if bool(f) else [float(lambda_edges[0]), float(lambda_edges[-1])] for f in flags]
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), lpt)

    # guillotine tree: membership from the raw window, descriptor with the clamped top edge
    tw, lw, root = tree["window_tau"], tree["window_lam"], tree["root"]
    band_index = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], root, tw, lw)
    group_tau_edges, group_lam_edges = ts.build_group_specs_tree(root, [clamped_top, float(tw[1])], lw)
    n_groups = int(group_tau_edges.shape[0])

    sorted_per_bin = ts.sort_weighted_opacity_per_tau_bin(
        atm=atm,
        odf=odf,
        interpolated_opacity=inv["interpolated_opacity"],
        tau_rosseland=inv["tau_ross"],
        band_index=band_index,
        group_tau_edges=group_tau_edges,
        wavelength_grid_subbins_centers=inv["wl_centers"],
        write_debug_json=False,
        verbose=False,
        rank_mode=rank_mode,
    )
    split_band_index = ts.build_split_band_index(
        sorted_per_bin,
        n_subbin_points=len(band_index),
        n_groups=n_groups,
        n_splits=n_splits,
        smooth_window=smooth_window,
        min_opacity_delta=min_opacity_delta,
        split_mode=split_mode,
    )
    n_bands = n_groups * n_splits
    _pre = dict(inv.get("band_pre") or {})
    _pre["odf_submajor"] = inv.get("odf_submajor")
    _pre["cont_submajor"] = inv.get("cont_submajor")
    _pre["kappa_total"] = inv.get("kappa_total")
    res = ts.calculate_tau_bin_opacities(odf=odf, cont=cont, band_index=split_band_index, n_bins=n_bands, pre=_pre)
    mixed = np.asarray(res["kappa_mixed"])  # [nT, nP, nBands]
    b_band = np.asarray(res["B_band"])  # [nT, nBands]
    members = np.asarray(res["members_per_band"])

    # Log tables without the boolean-mask temporaries: out=nan + where=>0 skips
    # the full-size where() copies (2 x 0.7M els). Transposes are views.
    with np.errstate(divide="ignore", invalid="ignore"):
        kap_tab = np.transpose(np.log(mixed, out=np.full_like(mixed, np.nan), where=mixed > 0), (2, 0, 1))
        b_tab = np.log(b_band, out=np.full_like(b_band, np.nan), where=b_band > 0).T
    kap_tab[members == 0] = np.nan

    q, _kz, q_per_band = _qrad_from_table(inv, kap_tab, b_tab, np.asarray(odf.T), np.asarray(odf.P))

    ltau = ref["ltau"]
    rho = ref["rho"]
    q_full = ref["q_full"]
    resid = (q - q_full) / rho
    # rms / max_abs are scored over the log10(tau_Ross) window (default WINDOW=(-5,3)); the
    # caller can narrow it to focus the fit on a depth slice. int_q stays whole-atmosphere.
    win = WINDOW if window is None else (float(window[0]), float(window[1]))
    in_win = (ltau >= min(win)) & (ltau <= max(win))
    if int(in_win.sum()) < 2:
        raise ValueError(f"scoring window {win} (log10 tau_Ross) covers < 2 atmosphere points; widen it")
    rms = float(np.sqrt(np.mean((resid[in_win]) ** 2)))
    max_abs = float(np.abs(resid[in_win]).max())
    int_q = float(-q.sum() * DZ / 1e10)
    int_full = float(-q_full.sum() * DZ / 1e10)

    return {
        "rms": rms,
        "max_abs": max_abs,
        "int_q_pct": (int_q - int_full) / int_full * 100.0,
        "window": (float(min(win)), float(max(win))),
        "q": q,
        "resid": resid,
        "ltau": ltau,
        "rho": rho,
        "q_full": q_full,
        "q_gray": ref["q_gray"],
        "q_golden": ref.get("q_golden"),
        "n_groups": int(n_groups),
        "n_bands": int(n_bands),
        "n_splits": int(n_splits),
        "split_mode": str(split_mode),
        "rank_mode": str(rank_mode),
        "n_empty": int((members == 0).sum()),
        "assigned": int((band_index >= 0).sum()),
        "total_subbins": int(len(band_index)),
        "members": members,
        "band_index": band_index,
        "group_tau_edges": group_tau_edges,
        "group_lam_edges": group_lam_edges,
        "q_per_band": q_per_band,
        "binning_tree": {
            "window_tau": [float(tw[0]), float(tw[1])],
            "window_lam": [float(lw[0]), float(lw[1])],
            "root": root,
        },
    }


def _kappa_dat_name(
    tau_edges,
    lambda_edges,
    flags,
    lambda_edges_per_tau,
    clamped_tau,
    n_bands,
    n_splits,
    binning_tree=None,
    tau_per_lambda=None,
):
    """Self-describing .dat filename for a binning (delegates to tausort per mode)."""
    if binning_tree is not None:
        return ts.build_kappa_dat_filename(nbands=n_bands, n_splits=n_splits, binning_tree=binning_tree)
    if tau_per_lambda is not None:
        return ts.build_kappa_dat_filename(
            nbands=n_bands,
            n_splits=n_splits,
            lambda_bin_edges=list(lambda_edges),
            tau_per_lambda=[list(x) for x in tau_per_lambda],
        )
    if lambda_edges_per_tau is not None:
        return ts.build_kappa_dat_filename(
            nbands=n_bands,
            n_splits=n_splits,
            lambda_bin_edges=[lambda_edges_per_tau[0][0], lambda_edges_per_tau[0][-1]],
            tau_bin_edges=clamped_tau,
            lambda_edges_per_tau=lambda_edges_per_tau,
        )
    return ts.build_kappa_dat_filename(
        nbands=n_bands,
        n_splits=n_splits,
        lambda_bin_edges=lambda_edges,
        tau_bin_edges=clamped_tau,
        split_along_lambda=list(flags),
    )


def save_kappa_dat(
    tau_edges,
    lambda_edges,
    flags,
    model=None,
    *,
    lambda_edges_per_tau=None,
    tau_per_lambda=None,
    splits=None,
    binning_tree=None,
    n_splits=3,
    path=None,
    min_opacity_delta=1.0,
    smooth_window=15,
    split_mode="fitted",
    rank_mode="weighted",
    split_lambda_spec=None,
    lambda_per_tau_spec=None,
    tau_per_lambda_spec=None,
):
    """Build the binning's C-format kappa table and write it to disk.

    Runs the same grouping + sort + band-average pipeline as `score_binning` but keeps the
    full opacity result, NaN-masks empty bands (as `tausort.main` does before saving), packs it
    with `tausort.build_kappa_band_comparison`, and writes it with `write_kappa_4_band_comparison`
    (`kap_mean = ln(mixed)` in `[nBands, NT, Np]`). `flags` may be None in per-tau mode. `path`
    overrides the output path; otherwise a self-describing name is used (in the CWD). `model`
    selects the atmosphere the binning runs on (bare filename under models/; None -> default).
    Grouping precedence: `binning_tree` > `splits` > `tau_per_lambda` > `lambda_edges_per_tau` > flags.
    Like `score_binning`, the raw CLI specs (`split_lambda_spec` / `lambda_per_tau_spec` /
    `tau_per_lambda_spec`) normalize to the list forms; passing both is an error.
    """
    if split_lambda_spec is not None:
        if flags is not None:
            raise ValueError("pass split_lambda_spec or flags, not both")
        flags = parse_split_lambda_flags(split_lambda_spec)
    if lambda_per_tau_spec is not None:
        if lambda_edges_per_tau is not None:
            raise ValueError("pass lambda_per_tau_spec or lambda_edges_per_tau, not both")
        lambda_edges_per_tau = [parse_edge_list(s) for s in lambda_per_tau_spec]
    if tau_per_lambda_spec is not None:
        if tau_per_lambda is not None:
            raise ValueError("pass tau_per_lambda_spec or tau_per_lambda, not both")
        tau_per_lambda = [parse_edge_list(s) for s in tau_per_lambda_spec]
    inv = inv_for(model)
    odf, cont, atm = inv["odf"], inv["cont"], inv["atm"]
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))
    clamped = None
    clamped_cols = None

    # Normalize every input mode into a guillotine tree so the tree path is the single grouping
    # implementation. Precedence: explicit `binning_tree` > splits > columns > per-tau-lambda > shared-flags.
    # The .dat filename still reflects the original mode (col vs pt vs tree vs sl) because the
    # untouched `binning_tree`/`tau_per_lambda`/`lambda_edges_per_tau`/`flags` params are
    # what _kappa_dat_name dispatches on below.
    tree = binning_tree
    if tree is None:
        if splits is not None:
            tw2 = [float(tau_edges[0]), float(tau_edges[1])]
            lw2 = [float(lambda_edges[0]), float(lambda_edges[1])]
            tree = qrad_optimize.tree_from_splits(tw2, lw2, splits)
        elif tau_per_lambda is not None:
            tree = qrad_optimize.tree_from_columns(list(lambda_edges), [list(x) for x in tau_per_lambda])
            # Filename parity with tausort.main (which clamps each column's top edge
            # to the atmosphere top before naming): the membership window stays raw,
            # only the name carries the clamped top.
            clamped_cols = []
            for col in tau_per_lambda:
                c = list(col)
                c[0] = clamped_top
                clamped_cols.append(c)
        elif lambda_edges_per_tau is not None:
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), [list(x) for x in lambda_edges_per_tau])
            clamped = list(tau_edges)
            clamped[0] = clamped_top
        else:
            lpt = [list(lambda_edges) if bool(f) else [float(lambda_edges[0]), float(lambda_edges[-1])] for f in flags]
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), lpt)
            clamped = list(tau_edges)
            clamped[0] = clamped_top

    tw, lw, root = tree["window_tau"], tree["window_lam"], tree["root"]
    band_index = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], root, tw, lw)
    group_tau_edges, _gl = ts.build_group_specs_tree(root, [clamped_top, float(tw[1])], lw)
    n_groups = int(group_tau_edges.shape[0])

    sorted_per_bin = ts.sort_weighted_opacity_per_tau_bin(
        atm=atm,
        odf=odf,
        interpolated_opacity=inv["interpolated_opacity"],
        tau_rosseland=inv["tau_ross"],
        band_index=band_index,
        group_tau_edges=group_tau_edges,
        wavelength_grid_subbins_centers=inv["wl_centers"],
        write_debug_json=False,
        verbose=False,
        rank_mode=rank_mode,
    )
    split_band_index = ts.build_split_band_index(
        sorted_per_bin,
        n_subbin_points=len(band_index),
        n_groups=n_groups,
        n_splits=n_splits,
        smooth_window=smooth_window,
        min_opacity_delta=min_opacity_delta,
        split_mode=split_mode,
    )
    n_bands = n_groups * n_splits
    _pre = dict(inv.get("band_pre") or {})
    _pre["odf_submajor"] = inv.get("odf_submajor")
    _pre["cont_submajor"] = inv.get("cont_submajor")
    _pre["kappa_total"] = inv.get("kappa_total")
    res = ts.calculate_tau_bin_opacities(odf=odf, cont=cont, band_index=split_band_index, n_bins=n_bands, pre=_pre)

    members = np.asarray(res["members_per_band"])
    empty = members == 0
    for key in ("kappa_planck", "kappa_rosseland", "kappa_mixed"):
        res[key][:, :, empty] = np.nan

    comparison = ts.build_kappa_band_comparison(res, odf)
    # Splits mode normalizes to a guillotine tree above; name it with the same tree
    # convention as an explicit binning_tree (splits callers pass flags=None, which the
    # shared-flags fallthrough cannot name). Flags/per-tau/columns naming is unchanged.
    name_tree = binning_tree if binning_tree is not None else (tree if splits is not None else None)
    name = _kappa_dat_name(
        tau_edges,
        lambda_edges,
        flags,
        lambda_edges_per_tau,
        clamped,
        n_bands,
        n_splits,
        binning_tree=name_tree,
        tau_per_lambda=(clamped_cols if tau_per_lambda is not None and name_tree is None else tau_per_lambda),
    )
    written = str(path) if path is not None else name
    ts.write_kappa_4_band_comparison(written, comparison)
    return written, name


def save_npy(
    tau_edges,
    lambda_edges,
    flags,
    model=None,
    *,
    lambda_edges_per_tau=None,
    tau_per_lambda=None,
    splits=None,
    binning_tree=None,
    n_splits=3,
    path=None,
    min_opacity_delta=1.0,
    smooth_window=15,
    split_mode="fitted",
    rank_mode="weighted",
    split_lambda_spec=None,
    lambda_per_tau_spec=None,
    tau_per_lambda_spec=None,
):
    """Build the binning's `.npy` opacity table (as `tausort main --tau-bin-output` writes it).

    Same grouping + sort + band-average pipeline as `save_kappa_dat`, but packs the linear
    planck/rosseland/mixed arrays with the authoritative group_tau/lam_edges descriptor via
    `tausort.save_tau_bin_opacities_npy` instead of the C-format `.dat`. Returns (written, name);
    the default name mirrors the `.dat` stem with a `.npy` suffix.
    """
    if split_lambda_spec is not None:
        if flags is not None:
            raise ValueError("pass split_lambda_spec or flags, not both")
        flags = parse_split_lambda_flags(split_lambda_spec)
    if lambda_per_tau_spec is not None:
        if lambda_edges_per_tau is not None:
            raise ValueError("pass lambda_per_tau_spec or lambda_edges_per_tau, not both")
        lambda_edges_per_tau = [parse_edge_list(s) for s in lambda_per_tau_spec]
    if tau_per_lambda_spec is not None:
        if tau_per_lambda is not None:
            raise ValueError("pass tau_per_lambda_spec or tau_per_lambda, not both")
        tau_per_lambda = [parse_edge_list(s) for s in tau_per_lambda_spec]
    inv = inv_for(model)
    odf, cont, atm = inv["odf"], inv["cont"], inv["atm"]
    clamped_top = float(-np.log10(inv["tau_ross"][inv["max_height_idx"]] + 0.2))
    tree = binning_tree
    if tree is None:
        if splits is not None:
            tw2 = [float(tau_edges[0]), float(tau_edges[1])]
            lw2 = [float(lambda_edges[0]), float(lambda_edges[1])]
            tree = qrad_optimize.tree_from_splits(tw2, lw2, splits)
        elif tau_per_lambda is not None:
            tree = qrad_optimize.tree_from_columns(list(lambda_edges), [list(x) for x in tau_per_lambda])
        elif lambda_edges_per_tau is not None:
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), [list(x) for x in lambda_edges_per_tau])
        else:
            lpt = [list(lambda_edges) if bool(f) else [float(lambda_edges[0]), float(lambda_edges[-1])] for f in flags]
            tree = qrad_optimize.tree_from_lpt(list(tau_edges), lpt)
    tw, lw, root = tree["window_tau"], tree["window_lam"], tree["root"]
    band_index = ts.assign_tree(inv["tau_at_lam1"], inv["wl_centers"], root, tw, lw)
    group_tau_edges, group_lam_edges = ts.build_group_specs_tree(root, [clamped_top, float(tw[1])], lw)
    n_groups = int(group_tau_edges.shape[0])
    sorted_per_bin = ts.sort_weighted_opacity_per_tau_bin(
        atm=atm,
        odf=odf,
        interpolated_opacity=inv["interpolated_opacity"],
        tau_rosseland=inv["tau_ross"],
        band_index=band_index,
        group_tau_edges=group_tau_edges,
        wavelength_grid_subbins_centers=inv["wl_centers"],
        write_debug_json=False,
        verbose=False,
        rank_mode=rank_mode,
    )
    split_band_index = ts.build_split_band_index(
        sorted_per_bin,
        n_subbin_points=len(band_index),
        n_groups=n_groups,
        n_splits=n_splits,
        smooth_window=smooth_window,
        min_opacity_delta=min_opacity_delta,
        split_mode=split_mode,
    )
    n_bands = n_groups * n_splits
    _pre = dict(inv.get("band_pre") or {})
    _pre["odf_submajor"] = inv.get("odf_submajor")
    _pre["cont_submajor"] = inv.get("cont_submajor")
    _pre["kappa_total"] = inv.get("kappa_total")
    res = ts.calculate_tau_bin_opacities(odf=odf, cont=cont, band_index=split_band_index, n_bins=n_bands, pre=_pre)
    members = np.asarray(res["members_per_band"])
    empty = members == 0
    for key in ("kappa_planck", "kappa_rosseland", "kappa_mixed"):
        res[key][:, :, empty] = np.nan
    clamped = None
    clamped_cols = None
    if tau_per_lambda is not None:
        clamped_cols = []
        for col in tau_per_lambda:
            c = list(col)
            c[0] = clamped_top
            clamped_cols.append(c)
    elif lambda_edges_per_tau is not None:
        clamped = list(tau_edges)
        clamped[0] = clamped_top
    elif flags is not None:
        clamped = list(tau_edges)
        clamped[0] = clamped_top
    dat_name = _kappa_dat_name(
        tau_edges,
        lambda_edges,
        flags,
        lambda_edges_per_tau,
        clamped,
        n_bands,
        n_splits,
        binning_tree=(binning_tree if binning_tree is not None else (tree if splits is not None else None)),
        tau_per_lambda=(clamped_cols if tau_per_lambda is not None else None),
    )
    stem = dat_name[:-4] if dat_name.endswith(".dat") else dat_name
    name = stem + ".npy"
    written = str(path) if path is not None else name
    # Mode-descriptor inputs for the .npy encoding mirror tausort.main's save call.
    lam_out = list(lw)
    if lambda_edges_per_tau is not None:
        lam_out = [lambda_edges_per_tau[0][0], lambda_edges_per_tau[0][-1]]
    elif lambda_edges is not None:
        lam_out = list(lambda_edges)
    ts.save_tau_bin_opacities_npy(
        Path(written),
        {
            "kappa_planck": res["kappa_planck"],
            "kappa_rosseland": res["kappa_rosseland"],
            "kappa_mixed": res["kappa_mixed"],
            "members_per_band": members,
        },
        temperature_grid=np.power(10.0, odf.T),
        pressure_grid=np.power(10.0, odf.P),
        group_tau_edges=group_tau_edges,
        group_lam_edges=group_lam_edges,
        n_splits=n_splits,
        lambda_bin_edges=lam_out,
        tau_edges_per_lambda=([list(c) for c in tau_per_lambda] if tau_per_lambda is not None else None),
        split_along_lambda=(list(flags) if flags is not None else None),
    )
    return written, name
