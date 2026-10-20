"""Per-band opacity-table memo — a prototype fast path for the band averaging.

Why
---
One optimizer evaluation is dominated by the band averaging over the ODF
sub-bins (~95% of the evaluation cost; see ``profile_eval.py``), not by the
transfer solve (~2%). The band averaging computes, for every band, a
``[nT, nP]`` Planck-mean and Rosseland-mean opacity table plus the blended
table of Eq. 12. Each of those tables is a function of that band's *member
set* alone: the ODF values, the sub-bin widths, the Planck weights and the
pressure grid are edge-independent, and the blend uses the band's own
Rosseland mean. Nothing about a band depends on any other band.

So a memo keyed by the member set lets a single-cut move reuse every band it
does not touch. Moving one cut changes the member sets of the two leaves
adjacent to it, i.e. 2 of the 5 leaves (6 of the 15 bands) of the winner
tiling; how much work that saves depends on how many ODF sub-bins those two
leaves hold, not on how many leaves there are.

The implementation mirrors ``tausort.calculate_tau_bin_opacities`` (the
sub-major path) operation for operation, so the memoized tables are
bit-identical to the library's. ``profile_eval.py`` checks that with
``np.array_equal`` on every table. The library is not modified: the memo is
opt-in, installed by patching ``tausort.calculate_tau_bin_opacities`` for the
duration of a measurement.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BandTableMemo", "install_memo", "uninstall_memo"]


class BandTableMemo:
    """Memoize the per-band opacity tables of ``calculate_tau_bin_opacities``.

    The cache key is the band's member set (the sorted column indices of the
    ODF sub-bins that fall into the band), so a band is recomputed only when
    its membership actually changes. Counters (``hits``, ``misses``,
    ``rows_copied``) expose the hit rate and the amount of gathered ODF data.

    Only the sub-major path of the library is reproduced (the one
    ``qrad_core`` uses: it passes ``pre["odf_submajor"]`` and
    ``pre["kappa_total"]``). Without those tables the call is delegated to the
    library function unchanged.
    """

    def __init__(self) -> None:
        self.cache: dict[bytes, tuple] = {}
        self.hits = 0
        self.misses = 0
        self.rows_copied = 0
        self.cache_bytes = 0

    def clear(self) -> None:
        """Drop every cached table (and reset the counters)."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        self.rows_copied = 0
        self.cache_bytes = 0

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _members(band_index: np.ndarray, n_bins: int) -> tuple[list[np.ndarray], np.ndarray]:
        """Member columns per band (in the library's band-major order) and their counts.

        Same argsort/searchsorted the library uses, so the member order (and
        hence the floating-point accumulation order) is identical.
        """
        bi = np.asarray(band_index)
        order = np.argsort(bi, kind="stable")
        b_sorted = bi[order]
        starts = np.searchsorted(b_sorted, np.arange(n_bins + 1), side="left")
        cols = [order[int(starts[b]) : int(starts[b + 1])] for b in range(n_bins)]
        counts = np.diff(starts).astype(np.int32)
        return cols, counts

    def _band_tables(self, odf, cols: np.ndarray, W_B, W_dB, pressure_linear, K, tau_transition: float):
        """The [nT, nP] tables of one band, from its member columns only.

        Mirrors the library's sub-major hot loop band by band: the same
        bincount accumulation for the Planck / dB-dT band sums, the same
        ``einsum`` for the Planck numerator, the same buffered divide for the
        Rosseland denominator, and the same Eq. 12 blend afterwards.
        """
        nt, np_ = odf.nt, odf.np
        m = int(cols.size)
        kap_planck = np.zeros((nt, np_), dtype=np.float64)
        kap_rosseland = np.zeros((nt, np_), dtype=np.float64)
        B_band = np.zeros(nt, dtype=np.float64)
        dBdT_band = np.zeros(nt, dtype=np.float64)
        if m == 0:
            kap_mixed = np.zeros((nt, np_), dtype=np.float64)
            return kap_planck, kap_rosseland, kap_mixed, B_band, dBdT_band

        # The band's ODF rows, gathered once (each member's (T, p) plane is
        # one contiguous row of the sub-major layout).
        Kb = K[cols]  # (m, nt*np) C-contiguous
        self.rows_copied += m
        planck_num = np.zeros(np_, dtype=np.float64)
        ros_denom = np.zeros(np_, dtype=np.float64)
        tmp_buf = np.empty((m, np_), dtype=np.float64)
        one = np.zeros(m, dtype=np.intp)
        for t in range(nt):
            wBt = W_B[t][cols]
            wdBt = W_dB[t][cols]
            B_band[t] = np.bincount(one, weights=wBt, minlength=1)[0]
            dBdT_band[t] = np.bincount(one, weights=wdBt, minlength=1)[0]
            kap = Kb[:, t * np_ : (t + 1) * np_]
            planck_num[:] = np.einsum("jp,j->p", kap, wBt)
            ros_denom[:] = np.divide(wdBt[:, np.newaxis], kap, out=tmp_buf).sum(axis=0)
            # The library writes these per band with a band-axis mask; for a
            # single band the mask degenerates to "this band is non-empty".
            if B_band[t] > 0.0:
                kap_planck[t] = planck_num / B_band[t]
            if dBdT_band[t] > 0.0:
                kap_rosseland[t] = dBdT_band[t] / ros_denom

        # Eq. 12 blend (per band: the transition uses the band's own Rosseland mean).
        tau_i = kap_rosseland * pressure_linear[np.newaxis, :] / 2.74e4
        mix_planck = np.power(2.0, -(tau_i / tau_transition))
        mix_planck = np.clip(mix_planck, 0.0, 1.0)
        kap_mixed = mix_planck * kap_planck + (1.0 - mix_planck) * kap_rosseland
        return kap_planck, kap_rosseland, kap_mixed, B_band, dBdT_band

    # -- the patched entry point -------------------------------------------
    def calculate(self, odf, cont, band_index, n_bins, tau_transition: float = 0.35, *, pre=None) -> dict:
        """Drop-in replacement for ``tausort.calculate_tau_bin_opacities``."""
        import tausort as ts

        if pre is None or pre.get("odf_submajor") is None or pre.get("kappa_total") is None:
            # No sub-major tables: delegate to the library (different accumulation
            # order, so it must not be mixed with the memoized tables).
            return ts.calculate_tau_bin_opacities(
                odf=odf, cont=cont, band_index=band_index, n_bins=n_bins, tau_transition=tau_transition, pre=pre
            )

        W_B = np.asarray(pre["W_B"], dtype=np.float64)
        W_dB = np.asarray(pre["W_dB"], dtype=np.float64)
        pressure_linear = np.asarray(pre["pressure_linear"], dtype=np.float64)
        K = np.asarray(pre["kappa_total"])

        cols, counts = self._members(band_index, n_bins)
        nt, np_ = odf.nt, odf.np
        kappa_planck = np.zeros((nt, np_, n_bins), dtype=np.float64)
        kappa_rosseland = np.zeros((nt, np_, n_bins), dtype=np.float64)
        kappa_mixed = np.zeros((nt, np_, n_bins), dtype=np.float64)
        B_band = np.zeros((nt, n_bins), dtype=np.float64)
        dBdT_band = np.zeros((nt, n_bins), dtype=np.float64)

        for b in range(n_bins):
            cb = cols[b]
            key = cb.tobytes()
            hit = self.cache.get(key)
            if hit is None:
                self.misses += 1
                hit = self._band_tables(odf, cb, W_B, W_dB, pressure_linear, K, tau_transition)
                self.cache[key] = hit
                self.cache_bytes += sum(a.nbytes for a in hit)
            else:
                self.hits += 1
            kp, kr, km, bb, db = hit
            kappa_planck[:, :, b] = kp
            kappa_rosseland[:, :, b] = kr
            kappa_mixed[:, :, b] = km
            B_band[:, b] = bb
            dBdT_band[:, b] = db

        return {
            "kappa_planck": kappa_planck,
            "kappa_rosseland": kappa_rosseland,
            "kappa_mixed": kappa_mixed,
            "B_band": B_band,
            "dBdT_band": dBdT_band,
            "members_per_band": counts,
        }


def install_memo(memo: BandTableMemo):
    """Patch ``tausort.calculate_tau_bin_opacities`` with the memo; return the original."""
    import tausort as ts

    original = ts.calculate_tau_bin_opacities

    def patched(odf, cont, band_index, n_bins, tau_transition: float = 0.35, *, pre=None):
        return memo.calculate(odf, cont, band_index, n_bins, tau_transition, pre=pre)

    ts.calculate_tau_bin_opacities = patched
    return original


def uninstall_memo(original) -> None:
    """Restore the library's ``calculate_tau_bin_opacities``."""
    import tausort as ts

    ts.calculate_tau_bin_opacities = original
