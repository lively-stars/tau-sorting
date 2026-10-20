"""Unit tests for the N-segment opacity split (the generalization of the 3-segment rule).

The split machinery lives in `tausort`:
  * `_segment_breaks_vectorized` — the N-segment tail-break search (the 3-segment
    case is the historical rule, bit for bit);
  * `_segment_ranges` — the band ranges of the N pieces;
  * `build_split_band_index` — the (group, segment) -> band index;
  * `_segment_breaks_equal_count` / `_segment_breaks_equal_log_width` — the
    fixed-fraction alternatives of the split ablation.

The data-free tests dominate (they need no ODF); the one ODF-dependent test
checks that a non-default split count scores and exports consistently.
"""

import unittest
from pathlib import Path

import numpy as np

from tausort import (
    _segment_breaks_equal_count,
    _segment_breaks_equal_log_width,
    _segment_breaks_vectorized,
    _segment_ranges,
    build_split_band_index,
)

REPO = Path(__file__).resolve().parent


def _reference_three_segment_breaks(s_bot, smooth_window=15, max_tail_frac_high=0.1):
    """The pre-generalization 3-segment search, verbatim (the regression reference).

    Vectorized prefix-sum SSE over the (low_len, high_len) candidate meshgrid,
    the middle piece at least min_mid long, first minimum in (low-outer,
    high-inner) order.
    """
    from group_derivatives import smooth_1d

    v = np.asarray(s_bot, dtype=float)
    pos = v[v > 0]
    y_data = np.log10(np.where(v <= 0, pos.min() * 1e-6, v)) if bool((v <= 0).any()) else np.log10(v)
    y_smooth = np.asarray(smooth_1d(y_data, window=smooth_window), dtype=float)
    n = y_smooth.size
    x = np.arange(n, dtype=float)
    min_lo = max(3, int(round(0.01 * n)))
    max_lo = max(min_lo + 1, int(round(0.20 * n)))
    min_hi = max(3, int(round(0.01 * n)))
    max_hi = max(min_hi + 1, int(round(max_tail_frac_high * n)))
    step = max(1, int(round(0.01 * n)))
    min_mid = max(1, int(round(0.20 * n)))
    px = np.concatenate(([0.0], np.cumsum(x)))
    pxx = np.concatenate(([0.0], np.cumsum(x * x)))
    py = np.concatenate(([0.0], np.cumsum(y_smooth)))
    pxy = np.concatenate(([0.0], np.cumsum(x * y_smooth)))
    pyy = np.concatenate(([0.0], np.cumsum(y_smooth * y_smooth)))

    def _sse(I, J):
        m = J - I + 1
        sx = px[J + 1] - px[I]
        sxx = pxx[J + 1] - pxx[I]
        sy = py[J + 1] - py[I]
        sxy = pxy[J + 1] - pxy[I]
        syy = pyy[J + 1] - pyy[I]
        denom = m * sxx - sx * sx
        safe = np.where(denom > 0.0, denom, 1.0)
        slope = np.where(denom > 0.0, (m * sxy - sx * sy) / safe, 0.0)
        intercept = np.where(denom > 0.0, (sy - slope * sx) / m, sy / m)
        return syy - intercept * sy - slope * sxy

    lows = np.arange(min_lo, max_lo + 1, step)
    highs = np.arange(min_hi, max_hi + 1, step)
    L, H = np.meshgrid(lows, highs, indexing="ij")
    B1 = L - 1
    B2 = n - H
    sse = (_sse(np.zeros_like(B1), B1) + _sse(B1, B2) + _sse(B2, np.full_like(B2, n - 1))).astype(float)
    sse[(n - L - H) < min_mid] = np.inf
    k = int(np.argmin(sse.ravel()))
    return int(B1.ravel()[k]), int(B2.ravel()[k])


def _curves():
    """A few synthetic bot-sorted opacity curves (all positive, ascending)."""
    n = 400
    yield np.logspace(-2, 3, n)  # plain log-linear
    yield np.logspace(-2, 3, n) ** 1.4  # convex
    yield np.logspace(-2, 3, n) ** 0.7  # concave
    rng = np.random.default_rng(7)
    yield np.sort(np.logspace(-1, 4, n) * (1.0 + 0.3 * rng.random(n)))  # noisy
    yield np.logspace(0, 1, 60)  # small group


def _make_group(member_indices, curve):
    """A sorted_per_bin entry whose bot-sorted curve is `curve`."""
    n = curve.size
    return {
        "member_indices": np.asarray(member_indices, dtype=np.int64),
        "sort_idx_bot": np.arange(n, dtype=np.int64),
        "sorted_weighted_kappa_bot": np.asarray(curve, dtype=float),
    }


class TestThreeSegmentUnchanged(unittest.TestCase):
    """n_splits=3 must reproduce the historical rule bit for bit."""

    def test_matches_reference_search(self):
        for curve in _curves():
            ref = _reference_three_segment_breaks(curve)
            got = _segment_breaks_vectorized(curve, n_segments=3)
            self.assertEqual(tuple(got), ref, f"curve n={curve.size}")

    def test_three_segment_ranges_match_segment_defs(self):
        from tausort import _segment_defs

        curve = next(iter(_curves()))
        b1, b2 = _segment_breaks_vectorized(curve, n_segments=3)
        got = [(lo, hi) for lo, hi in _segment_ranges([b1, b2], curve.size)]
        want = [(lo, hi) for _name, lo, hi in _segment_defs(b1, b2, None, False, curve.size)]
        self.assertEqual(got, want)


class TestNSegmentRule(unittest.TestCase):
    def test_breaks_are_sorted_and_inside_the_curve(self):
        for curve in _curves():
            n = curve.size
            for n_seg in (2, 3, 4, 5, 6):
                breaks = _segment_breaks_vectorized(curve, n_segments=n_seg)
                self.assertEqual(len(breaks), n_seg - 1)
                self.assertEqual(breaks, sorted(breaks))
                self.assertTrue(all(0 <= b < n for b in breaks))

    def test_one_segment_has_no_breaks(self):
        curve = next(iter(_curves()))
        self.assertEqual(_segment_breaks_vectorized(curve, n_segments=1), [])

    def test_segment_ranges_tile_the_curve(self):
        curve = next(iter(_curves()))
        n = curve.size
        for n_seg in (1, 2, 3, 4, 5, 6):
            breaks = _segment_breaks_vectorized(curve, n_segments=n_seg)
            ranges = _segment_ranges(breaks, n)
            self.assertEqual(len(ranges), n_seg)
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], n)
            for a, b in zip(ranges[:-1], ranges[1:]):
                self.assertEqual(a[1], b[0], "pieces must tile without gaps or overlaps")

    def test_more_segments_never_increase_the_fit_residual(self):
        """The N-segment fit is at least as good as the (N-1)-segment one.

        The N-segment search has the same objective (total least-squares SSE of
        the pieces) and more pieces, so the residual cannot grow.
        """
        from group_derivatives import smooth_1d

        def total_sse(curve, n_seg):
            v = np.asarray(curve, dtype=float)
            y = np.log10(v)
            ys = np.asarray(smooth_1d(y, window=15), dtype=float)
            n = ys.size
            x = np.arange(n, dtype=float)
            px = np.concatenate(([0.0], np.cumsum(x)))
            pxx = np.concatenate(([0.0], np.cumsum(x * x)))
            py = np.concatenate(([0.0], np.cumsum(ys)))
            pxy = np.concatenate(([0.0], np.cumsum(x * ys)))
            pyy = np.concatenate(([0.0], np.cumsum(ys * ys)))

            def sse(i, j):
                m = j - i + 1
                sx = px[j + 1] - px[i]
                sxx = pxx[j + 1] - pxx[i]
                sy = py[j + 1] - py[i]
                sxy = pxy[j + 1] - pxy[i]
                syy = pyy[j + 1] - pyy[i]
                denom = m * sxx - sx * sx
                safe = np.where(denom > 0.0, denom, 1.0)
                slope = np.where(denom > 0.0, (m * sxy - sx * sy) / safe, 0.0)
                intercept = np.where(denom > 0.0, (sy - slope * sx) / m, sy / m)
                return syy - intercept * sy - slope * sxy

            breaks = _segment_breaks_vectorized(curve, n_segments=n_seg)
            windows = []
            prev = 0
            for b in breaks:
                windows.append((prev, b))
                prev = b
            windows.append((prev, n - 1))
            return sum(sse(i, j) for i, j in windows)

        for curve in _curves():
            if curve.size < 100:
                continue
            sse3 = total_sse(curve, 3)
            for n_seg in (4, 5, 6):
                self.assertLessEqual(total_sse(curve, n_seg), sse3 * (1 + 1e-9) + 1e-9)


class TestBandIndex(unittest.TestCase):
    def _groups(self):
        g0 = np.arange(0, 200)
        g1 = np.arange(400, 600)
        curve = np.logspace(-2, 3, 200)
        return {0: _make_group(g0, curve), 1: _make_group(g1, curve * 3.0)}, g0, g1

    def test_factorization_for_many_split_counts(self):
        sorted_per_bin, g0, g1 = self._groups()
        n_subbin_points = 1000
        for n_splits in (1, 2, 3, 4, 5, 6):
            idx = build_split_band_index(sorted_per_bin, n_subbin_points, n_groups=2, n_splits=n_splits)
            self.assertTrue(np.all(idx >= -1))
            self.assertTrue(np.all(idx < 2 * n_splits))
            for g, members in ((0, g0), (1, g1)):
                bands = idx[members]
                # band -> (group = band // n_splits, split = band % n_splits)
                self.assertTrue(np.all(bands // n_splits == g))
                self.assertTrue(np.all((bands % n_splits) >= 0))
                self.assertTrue(np.all((bands % n_splits) < n_splits))
                # the group is partitioned over the segments (all pieces non-empty)
                self.assertEqual(len(np.unique(bands)), n_splits)
                # the union of the group's bands is the group
                assigned = np.flatnonzero(idx // n_splits == g)
                np.testing.assert_array_equal(np.sort(assigned), np.sort(members))

    def test_single_split_is_the_whole_group(self):
        sorted_per_bin, g0, g1 = self._groups()
        idx = build_split_band_index(sorted_per_bin, 1000, n_groups=2, n_splits=1)
        np.testing.assert_array_equal(idx[g0], np.zeros(g0.size, dtype=np.int32))
        np.testing.assert_array_equal(idx[g1], np.ones(g1.size, dtype=np.int32))

    def test_more_splits_refine_the_same_group(self):
        """Every member of a group keeps its group, only the segment changes."""
        sorted_per_bin, g0, g1 = self._groups()
        idx3 = build_split_band_index(sorted_per_bin, 1000, n_groups=2, n_splits=3)
        idx5 = build_split_band_index(sorted_per_bin, 1000, n_groups=2, n_splits=5)
        self.assertTrue(np.array_equal(idx3 // 3, idx5 // 5))


class TestFixedFractionAlternatives(unittest.TestCase):
    def test_equal_count_pieces_have_equal_sizes(self):
        curve = np.logspace(-2, 3, 400)
        for n_seg in (2, 3, 4, 5):
            breaks = _segment_breaks_equal_count(curve.size, n_seg)
            sizes = [hi - lo for lo, hi in _segment_ranges(breaks, curve.size)]
            self.assertEqual(len(sizes), n_seg)
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_equal_log_width_pieces_have_equal_log_widths(self):
        from group_derivatives import smooth_1d

        curve = np.logspace(-2, 3, 400)
        y = np.log10(curve)
        ys = np.asarray(smooth_1d(y, window=15), dtype=float)
        for n_seg in (2, 3, 4, 5):
            breaks = _segment_breaks_equal_log_width(curve, n_seg)
            ranges = _segment_ranges(breaks, curve.size)
            widths = [ys[hi - 1] - ys[lo] for lo, hi in ranges]
            total = ys[-1] - ys[0]
            for w in widths:
                self.assertAlmostEqual(w, total / n_seg, delta=0.15 * total / n_seg + 1e-9)

    def test_alternatives_produce_a_valid_band_index(self):
        curve = np.logspace(-2, 3, 200)
        members = np.arange(200)
        for mode in ("equal_count", "equal_log_width"):
            idx = build_split_band_index(
                {0: _make_group(members, curve)},
                300,
                n_groups=1,
                n_splits=3,
                split_mode=mode,
            )
            self.assertTrue(np.all(idx[members] >= 0))
            self.assertTrue(np.all(idx[members] < 3))
            self.assertEqual(len(np.unique(idx[members])), 3)

    def test_unknown_mode_raises(self):
        curve = np.logspace(-2, 3, 200)
        members = np.arange(200)
        with self.assertRaises(Exception):
            build_split_band_index(
                {0: _make_group(members, curve)},
                300,
                n_groups=1,
                n_splits=3,
                split_mode="nope",
            )


class TestScorerInjection(unittest.TestCase):
    """The injected `score_fn` of the optimizer keeps its 4-positional signature."""

    def test_injected_scorer_ignores_the_new_keywords(self):
        import qrad_optimize as qo

        calls = []

        def fake(tau, lam, flags, model, *, binning_tree=None):
            calls.append(binning_tree)
            return {"rms": 1e8, "max_abs": 0.0, "int_q_pct": 0.0, "n_empty": 0, "n_groups": 1}

        tree = qo.tree_from_lpt([-0.63, 7.0], [[3.0, 5.0]])
        evaluate, _state = qo.make_evaluator(
            "X",
            score_fn=fake,
            n_splits=4,
            split_mode="equal_count",
            rank_mode="raw_kappa",
        )
        cost, _raw = evaluate(binning_tree=tree)
        self.assertEqual(cost, 1e8)
        self.assertEqual(len(calls), 1)

    def test_optimizer_runs_with_an_injected_scorer_and_n_splits(self):
        import qrad_optimize as qo

        def fake(tau, lam, flags, model, *, binning_tree=None, window=None):
            return {"rms": 1e8, "max_abs": 0.0, "int_q_pct": 0.0, "n_empty": 0, "n_groups": 1}

        res = qo.optimize_qrad([-0.63, 7.0], [3.0, 5.0], flags=[True], score_fn=fake, n_splits=2, max_evals=5)
        self.assertIn("binning_tree", res)


class TestDataDependentScoring(unittest.TestCase):
    """ODF-dependent: the split count reaches the scorer and the .dat export."""

    @staticmethod
    def _data_ready():
        odf_ok = (REPO / "ODF_format.npy").exists() or (REPO / "ODF_nc_format.nc").exists()
        return odf_ok and (REPO / "continuumabs.dat").exists() and (REPO / "models" / "G2_1D.dat").exists()

    def test_scores_for_several_split_counts(self):
        if not self._data_ready():
            self.skipTest("ODF / continuum / models/G2_1D.dat not present")
        import json

        import qrad_core as qc
        import qrad_optimize as qo

        tree = qo.tree_from_lpt([-0.63, 0.3488, 1.2275, 2.885, 7.0], [[3.0, 3.82, 5.0]] * 4)
        for n_splits in (1, 2, 3, 4, 5):
            r = qc.score_binning(None, None, None, "G2_1D.dat", binning_tree=tree, n_splits=n_splits)
            self.assertEqual(r["n_splits"], n_splits)
            self.assertEqual(r["n_bands"], r["n_groups"] * n_splits)
            self.assertTrue(np.isfinite(r["rms"]))
            # the band axis factorizes as band -> (group, split)
            self.assertEqual(r["members"].size, r["n_bands"])

    def test_kappa_dat_round_trip_with_four_splits(self):
        if not self._data_ready():
            self.skipTest("ODF / continuum / models/G2_1D.dat not present")
        import tempfile

        import qrad_core as qc
        import qrad_optimize as qo
        from kappa_band_reader import read_kappa_4_band_comparison

        tree = qo.tree_from_lpt([-0.63, 0.3488, 1.2275, 2.885, 7.0], [[3.0, 3.82, 5.0]] * 4)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sp4.dat"
            written, name = qc.save_kappa_dat(
                None,
                None,
                None,
                "G2_1D.dat",
                binning_tree=tree,
                n_splits=4,
                path=path,
            )
            self.assertIn("sp4", name)
            back = read_kappa_4_band_comparison(path)
            # the tree has 4 tau groups x 2 lambda cells = 8 leaves -> 8 x 4 bands
            self.assertEqual(back.kap_mean.shape[0], 8 * 4)
            self.assertEqual(back.kap_mean.shape[0], back.B_band.shape[0])

    def test_the_model_cache_is_independent_of_the_split_count(self):
        """The per-model caches live above the split, so a different n_splits must
        not change the 3-segment score, whatever was scored before."""
        if not self._data_ready():
            self.skipTest("ODF / continuum / models/G2_1D.dat not present")
        import json

        import qrad_core as qc

        tree = json.load(open(REPO / "trees" / "released" / "trees__best_436.json"))
        ref = 40399420.57924528  # the released value of this tree
        for ns in (5, 1, 4, 3):
            r = qc.score_binning(None, None, None, "G2_1D.dat", binning_tree=tree, n_splits=ns)
            self.assertEqual(r["n_splits"], ns)
        r3 = qc.score_binning(None, None, None, "G2_1D.dat", binning_tree=tree, n_splits=3)
        self.assertEqual(r3["rms"], ref)


if __name__ == "__main__":
    unittest.main()
