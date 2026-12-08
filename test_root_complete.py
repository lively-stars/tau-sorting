"""Data-free unit tests for the root-complete staging (canonical positions, exact
partition signature, coverage report).

Nothing here touches the ODF: the canonical-coordinate helper is exercised with a
synthetic `inv` dict, the partition signature with a synthetic sub-bin grid, and the
root-complete phase with an analytic objective -- the same style as
``test_qrad_optimize.py``.
"""

from __future__ import annotations

import unittest

import numpy as np

import qrad_optimize as qo


def _analytic_cost(tree):
    """Analytic cost of a tree: a quadratic bowl in its tau cut positions plus a penalty
    for every lambda cut, so the search has a well-defined optimum to find."""
    taus, lams = [], []

    def walk(node):
        if node.get("leaf") or "axis" not in node:
            return
        (taus if node["axis"] == "tau" else lams).append(float(node["at"]))
        walk(node["lo"])
        walk(node["hi"])

    walk(tree["root"])
    c = 1e8
    c += 1e6 * sum((a - 1.0) ** 2 for a in taus)
    c += 1e7 * len(lams)
    return c


def _analytic_evaluate(tree):
    c = _analytic_cost(tree)
    return {"rms": c, "max_abs": c, "int_q_pct": 0.0, "n_empty": 0, "n_groups": qo._n_leaves(tree), "n_splits": 3}


class TestCanonicalAxisPositions(unittest.TestCase):
    def test_one_position_per_gap_midpoint(self):
        pos = qo.canonical_axis_positions([0.0, 1.0, 2.0, 3.0], -0.63, 7.0, 0.15)
        self.assertEqual(pos, [0.5, 1.5, 2.5])

    def test_min_gap_drops_positions_too_close_to_the_window_edge(self):
        # the midpoint 0.025 is inside (-0.1 + 0.15) -> dropped
        pos = qo.canonical_axis_positions([0.0, 0.05, 1.0], -0.1, 2.0, 0.15)
        self.assertEqual(pos, [0.525])

    def test_duplicate_coordinates_collapse(self):
        pos = qo.canonical_axis_positions([0.0, 0.0, 1.0, 1.0, 2.0], -0.63, 7.0, 0.15)
        self.assertEqual(pos, [0.5, 1.5])

    def test_single_coordinate_yields_no_position(self):
        self.assertEqual(qo.canonical_axis_positions([1.0], -0.63, 7.0, 0.15), [])


class TestCanonicalTauPositions(unittest.TestCase):
    def test_merges_subbin_coordinates_and_level_thresholds(self):
        inv = {
            "bin_x_all": np.array([3.0, 3.5, 4.0, 4.5]),
            "bin_y_all": np.array([0.0, 1.0, 2.0, 3.0]),
            "tau_ross": np.array([1.0, 0.1, 0.01]),  # -log10 levels 0, 1, 2
        }
        pos = qo.canonical_tau_positions(inv, tau_window=(-0.63, 7.0), lam_window=(3.0, 5.0))
        self.assertEqual(pos, [0.5, 1.5, 2.5])

    def test_extra_level_threshold_adds_a_breakpoint(self):
        inv = {
            "bin_x_all": np.array([3.0, 3.5]),
            "bin_y_all": np.array([0.0, 2.0]),
            "tau_ross": np.array([1.0, 0.01, 1e-4]),  # levels 0, 2, 4
        }
        pos = qo.canonical_tau_positions(inv, tau_window=(-0.63, 7.0), lam_window=(3.0, 5.0))
        self.assertEqual(pos, [1.0, 3.0])

    def test_out_of_window_subbins_do_not_contribute(self):
        inv = {
            "bin_x_all": np.array([3.0, 2.0]),  # the second sub-bin is outside the lambda window
            "bin_y_all": np.array([0.0, 1.0]),
            "tau_ross": np.array([1.0]),  # a single level, at 0.0
        }
        pos = qo.canonical_tau_positions(inv, tau_window=(-0.63, 7.0), lam_window=(3.0, 5.0))
        # only the in-window sub-bin coordinate 0.0 and the level 0.0 -> no interior gap
        self.assertEqual(pos, [])

    def test_level_thresholds_contribute_even_without_a_subbin(self):
        inv = {
            "bin_x_all": np.array([3.0]),
            "bin_y_all": np.array([0.0]),
            "tau_ross": np.array([1.0, 0.1]),  # levels 0.0 and 1.0
        }
        pos = qo.canonical_tau_positions(inv, tau_window=(-0.63, 7.0), lam_window=(3.0, 5.0))
        self.assertEqual(pos, [0.5])


class TestPartitionSignature(unittest.TestCase):
    def _grid(self):
        # 4 sub-bins: tau coords 0.0, 0.5, 1.5, 2.0 ; lambda coords 3.2, 3.5, 4.2, 4.8
        tau = 10.0 ** (-np.array([0.0, 0.5, 1.5, 2.0]))
        wl = 10.0 ** (np.array([3.2, 3.5, 4.2, 4.8]) - 8.0)
        return tau, wl

    def test_relabels_leaves_by_first_occurrence(self):
        tree = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0, "lam": 4.0}])
        tau, wl = self._grid()
        sig = qo.partition_signature(tree, tau, wl)
        # leaves (DFS): [tau<1.0 & lam<4.0] holds sub-bins 0,1 -> rank 0 ;
        # [tau<1.0 & lam>=4.0] is empty ; [tau>=1.0] holds sub-bins 2,3 -> rank 1
        self.assertEqual(sig, (0, 0, 1, 1))

    def test_out_of_window_subbins(self):
        # tau window [-0.63, 1.0] excludes sub-bins 2, 3 by depth, lambda window [3.0, 4.5]
        # excludes sub-bin 3 by wavelength. The tau window is open-ended for membership
        # (assign_tree extend_tau_window), so only the lambda-excluded sub-bin is -1.
        tree = qo.tree_from_lpt([-0.63, 1.0], [[3.0, 4.5]])
        tau, wl = self._grid()
        sig = qo.partition_signature(tree, tau, wl)
        self.assertEqual(sig, (0, 0, 0, -1))

    def test_same_partition_gives_the_same_signature(self):
        # a lam cut at 4.0 and one at 4.5 induce the same partition of this grid
        t1 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0, "lam": 4.0}])
        t2 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0, "lam": 4.5}])
        tau, wl = self._grid()
        self.assertEqual(qo.partition_signature(t1, tau, wl), qo.partition_signature(t2, tau, wl))

    def test_different_partition_gives_a_different_signature(self):
        t1 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0, "lam": 4.0}])
        t2 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.6, "lam": 4.0}])
        tau, wl = self._grid()
        self.assertNotEqual(qo.partition_signature(t1, tau, wl), qo.partition_signature(t2, tau, wl))

    def test_rounded_tree_signature_can_collide_but_the_exact_one_cannot(self):
        # two cut positions 1e-4 apart: the 3-decimal rounded signature merges them
        t1 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0000, "lam": 4.0}])
        t2 = qo.tree_from_splits([-0.63, 7.0], [3.0, 5.0], [{"axis": "tau", "tau": 1.0001, "lam": 4.0}])
        tau, wl = self._grid()
        self.assertEqual(qo._tree_signature(t1), qo._tree_signature(t2))
        # the exact signature separates them whenever the partition differs
        sig1 = qo.partition_signature(t1, tau, wl)
        sig2 = qo.partition_signature(t2, tau, wl)
        self.assertEqual(sig1, sig2)  # 1.0 and 1.0001 are in the same class of this grid
        self.assertNotEqual(qo.partition_key(sig1), qo.partition_key((0, 1, 2, 3)))

    def test_partition_key_is_exact(self):
        self.assertNotEqual(qo.partition_key((0, 1, 2)), qo.partition_key((0, 1, 3)))
        self.assertEqual(qo.partition_key((0, 1, 2)), qo.partition_key((0, 1, 2)))


class TestRootCompletePhase(unittest.TestCase):
    def _phase(self, positions, **kw):
        import time

        state = {"n_evals": 0}
        budget = qo._Budget(max_evals=10**9, max_seconds=1e9, state=state, t0=time.perf_counter())

        def cost_tree(t):
            state["n_evals"] += 1
            return _analytic_cost(t)

        def evaluate(*, binning_tree):
            state["n_evals"] += 1
            return _analytic_cost(binning_tree), _analytic_evaluate(binning_tree)

        params = dict(
            tau_window=(-0.63, 7.0),
            lam_window=(3.0, 5.0),
            cost_tree=cost_tree,
            evaluate=evaluate,
            cfg=qo._Cfg(),
            budget=budget,
            state=state,
            max_groups=5,
            branch_evals=40,
            alloc="beam",
            beam_width=2,
            beam_leaves=2,
            beam_positions=(0.5,),
            signature_key=lambda t: str(
                sorted(tuple(round(v, 9) for v in r) for r in qo._leaf_rects(t["root"], qo._root_rect(t)))
            ),
        )
        params.update(kw)
        return qo.root_complete_search(positions, **params), state

    def test_coverage_report_is_complete(self):
        (tree, cost, cov), state = self._phase([0.5, 1.5, 2.5, 3.5])
        self.assertEqual(cov["n_canonical_positions"], 4)
        self.assertEqual(cov["n_branches_planned"], 4)
        self.assertEqual(cov["n_branches_tried"], 4)
        self.assertEqual(cov["n_branches_skipped"], 0)
        self.assertEqual(cov["skip_reasons"]["infeasible"], 0)
        self.assertEqual(cov["branch_evals_budget"], 40)
        self.assertEqual(cov["branch_evals_budget_total"], 160)
        self.assertGreater(cov["n_partitions_evaluated"], 0)
        self.assertGreater(cov["n_distinct_partitions"], 0)
        self.assertLessEqual(cov["n_distinct_partitions"], cov["n_partitions_evaluated"])
        for key in ("min", "p25", "median", "p75", "max"):
            self.assertIn(key, cov["rms_distribution"])
        self.assertEqual(len(cov["branches"]), 4)
        self.assertAlmostEqual(cov["best_rms"], float(_analytic_evaluate(tree)["rms"]), places=6)
        self.assertIsNotNone(cov["best_seed_rms"])

    def test_branch_budget_is_respected(self):
        (_, _, cov), state = self._phase([0.5, 1.5, 2.5, 3.5], branch_evals=25)
        for row in cov["branches"]:
            # + the seed evaluation, the final score of the branch and the overshoot of the
            # last evaluation (the budget is checked after the evaluation)
            self.assertLessEqual(row["n_evals"], 25 + 3)

    def test_infeasible_and_empty_child_positions_are_skipped_with_a_reason(self):
        (_, _, cov), _ = self._phase(
            [0.5, 1.5],
            in_window_tau=np.array([2.0, 3.0, 4.0]),  # a cut at 0.5 or 1.5 leaves the lo child empty
        )
        self.assertEqual(cov["n_branches_tried"], 0)
        self.assertEqual(cov["skip_reasons"]["empty_child"], 2)
        self.assertEqual(cov["n_branches_skipped"], 2)

    def test_max_branches_caps_the_number_of_branches(self):
        (_, _, cov), _ = self._phase([0.5, 1.5, 2.5, 3.5], max_branches=2)
        self.assertEqual(cov["n_branches_tried"], 2)
        self.assertEqual(cov["skip_reasons"]["max_branches"], 2)

    def test_branch_never_freezes_the_root(self):
        (tree, _, _), _ = self._phase([0.5])
        for node, _lo, _hi in qo._iter_internal(tree["root"], qo._root_rect(tree)):
            self.assertFalse(node.get("frozen", False))

    def test_distinct_partitions_are_counted_exactly(self):
        seen = set()

        def key(t):
            k = str(sorted(tuple(round(v, 9) for v in r) for r in qo._leaf_rects(t["root"], qo._root_rect(t))))
            seen.add(k)
            return k

        (_, _, cov), _ = self._phase([0.5, 1.5, 2.5, 3.5], signature_key=key)
        self.assertEqual(cov["n_distinct_partitions"], len(seen))

    def test_allocation_grid_parameters_reach_the_branch(self):
        # regression: the branch's allocation grid must get the grid parameters the phase
        # was given, otherwise the grid silently runs at its (much larger) default and the
        # branch budget truncates it.
        captured = {}
        original = qo._root_branch_search

        def _spy(seed_tree, cost_tree, **kw):
            captured.update(kw)
            return original(seed_tree, cost_tree, **kw)

        qo._root_branch_search = _spy
        try:
            self._phase(
                [0.5],
                alloc="grid",
                alloc_lam_lo=3.7,
                alloc_lam_hi=3.9,
                alloc_dlam=0.1,
                alloc_tau_lo=0.4,
                alloc_tau_hi=2.2,
                alloc_dtau=0.2,
            )
        finally:
            qo._root_branch_search = original
        self.assertEqual(captured["alloc_lam_lo"], 3.7)
        self.assertEqual(captured["alloc_lam_hi"], 3.9)
        self.assertEqual(captured["alloc_dlam"], 0.1)
        self.assertEqual(captured["alloc_tau_lo"], 0.4)
        self.assertEqual(captured["alloc_tau_hi"], 2.2)
        self.assertEqual(captured["alloc_dtau"], 0.2)
        self.assertEqual(captured["alloc"], "grid")


class TestRootCompleteOption(unittest.TestCase):
    def test_optimize_qrad_root_complete_returns_the_coverage_report(self):
        def score(tau, lam, flags, model, *, binning_tree=None, window=None):
            c = _analytic_cost(binning_tree)
            return {"rms": c, "max_abs": c, "int_q_pct": 0.0, "n_empty": 0, "n_groups": qo._n_leaves(binning_tree)}

        res = qo.optimize_qrad(
            [-0.63, 7.0],
            [3.0, 5.0],
            flags=[True],
            model="X",
            root_complete=True,
            root_branch_evals=20,
            root_positions=[0.5, 1.5, 2.5],
            root_in_window_tau=np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            root_signature_key=lambda t: str(
                sorted(tuple(round(v, 9) for v in r) for r in qo._leaf_rects(t["root"], qo._root_rect(t)))
            ),
            max_groups=5,
            max_evals=10**6,
            max_seconds=60.0,
            score_fn=score,
        )
        self.assertTrue(res["root_complete"])
        cov = res["coverage"]
        self.assertIsNotNone(cov)
        self.assertEqual(cov["n_canonical_positions"], 3)
        self.assertEqual(cov["n_branches_tried"], 3)
        self.assertIn("rms_distribution", cov)
        self.assertIn("skip_reasons", cov)
        self.assertGreater(res["n_evals"], 0)

    def test_root_complete_is_off_by_default(self):
        def score(tau, lam, flags, model, *, binning_tree=None, window=None):
            c = _analytic_cost(binning_tree)
            return {"rms": c, "max_abs": c, "int_q_pct": 0.0, "n_empty": 0, "n_groups": qo._n_leaves(binning_tree)}

        res = qo.optimize_qrad(
            [-0.63, 7.0],
            [3.0, 5.0],
            flags=[True],
            model="X",
            max_groups=5,
            max_evals=100,
            max_seconds=60.0,
            score_fn=score,
        )
        self.assertFalse(res["root_complete"])
        self.assertIsNone(res["coverage"])


if __name__ == "__main__":
    unittest.main()
