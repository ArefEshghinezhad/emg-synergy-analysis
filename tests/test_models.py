import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

from runnerwpt.alignment import align, assignment_gap, phase_summary, temporal
from runnerwpt.factors import (
    common_rank,
    cycle_stability,
    fit,
    match,
    normalize,
    rule,
    vaf,
)
from runnerwpt.settings import CONDITIONS, PHASE, Config
from runnerwpt.statistics import exact_k, holm, primary, secondary, simultaneous


class Models(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(142)
        self.W = np.array(
            [
                [1, 0, 0],
                [0.5, 0, 0.1],
                [0, 0.7, 0.3],
                [0, 0.6, 0.1],
                [0.3, 0.4, 0.4],
                [0.2, 0.2, 0.3],
                [0, 1, 0],
                [0, 0, 1.0],
            ]
        )
        self.C = r.uniform(0.1, 1.0, size=(4, len(PHASE), 3))
        self.x = self.C @ self.W.T
        self.cfg = Config(starts=6, jackknife_starts=3)

    def test_normalization_preserves_product(self):
        w, c = normalize(self.W, self.C)
        np.testing.assert_allclose(c @ w.T, self.x, rtol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(w, axis=0), 1.0)

    def test_known_rank_and_reproducibility(self):
        f = fit(self.x, 3, self.cfg)
        self.assertGreater(f.vaf, 99.9)
        self.assertLess(fit(self.x, 2, self.cfg).vaf, 99.0)
        self.assertTrue(np.all(f.W >= 0) and np.all(f.C >= 0))
        np.testing.assert_allclose(f.W, fit(self.x, 3, self.cfg).W)
        np.testing.assert_allclose(f.C @ f.W.T, self.x, atol=0.025)
        self.assertEqual(fit(self.x, 8, self.cfg).method, "identity_ceiling")
        self.assertAlmostEqual(fit(self.x, 8, self.cfg).vaf, 100.0)
        with self.assertRaises(ValueError):
            fit(-self.x, 2, self.cfg)

    def test_rank_one_svd(self):
        x = self.C[:, :, :1] * np.arange(1.0, 9.0)
        self.assertAlmostEqual(fit(x, 1, self.cfg).vaf, 100.0)
        np.testing.assert_allclose(
            fit(x, 1, self.cfg).W[:, 0], np.arange(1, 9) / np.linalg.norm(np.arange(1, 9))
        )

    def test_uncentered_no_clipping(self):
        self.assertAlmostEqual(vaf(self.x, 0 * self.x)[0], 0.0)
        self.assertAlmostEqual(vaf(self.x, 3 * self.x)[0], -300.0)
        g, local = vaf(self.x, 0.5 * self.x)
        self.assertAlmostEqual(g, 75.0)
        np.testing.assert_allclose(local, 75.0)

    def test_rank_criteria_no_artificial_gain(self):
        curve = {
            i: SimpleNamespace(vaf=v, local=np.array([v, 88]))
            for i, v in enumerate([72, 90, 94, 95, 96, 98, 99, 100], 1)
        }
        s, g = rule(curve)
        self.assertEqual(s["k90"], 2)
        self.assertEqual(s["k95"], 4)
        self.assertIsNone(s["k95_next_lt1"])
        self.assertTrue(np.isnan(g[8]))
        curve[7].vaf = 99.1
        self.assertEqual(rule(curve)[0]["k95_next_lt1"], 7)
        self.assertEqual(common_rank([3, 4, 4, 5, 3], Config(rank_rule="mode")), 3)
        self.assertIsNone(common_rank([8, 8, 7], Config(rank_rule="mode")))
        self.assertEqual(common_rank([3, 3], Config(common_k=4)), 4)

    def test_coverage_uses_actual_per_channel_vaf(self):
        def mock(k):
            return {
                i: SimpleNamespace(vaf=95 if i >= 2 else 60, local=np.array([75 if i >= k else 65]))
                for i in range(1, 9)
            }

        c = [mock(3) for _ in range(9)] + [mock(4)]
        self.assertEqual(common_rank([2] * 10, self.cfg, c), 3)
        c[1] = mock(4)
        self.assertEqual(common_rank([2] * 10, self.cfg, c), 4)
        c = [mock(8) for _ in range(10)]
        self.assertIsNone(common_rank([2] * 10, self.cfg, c))

    def test_joint_permutation_of_w_and_c(self):
        w, c = normalize(self.W, self.C)
        t = np.tile(
            np.stack([np.exp(-(((PHASE - h) / 8) ** 2)) for h in [20, 55, 85]], axis=1), (3, 1, 1)
        )
        fits = {}
        ids = ["a", "b", "c"]
        for z, r in enumerate(ids):
            for u, key in enumerate(CONDITIONS):
                order = np.roll(np.arange(3), z + u)
                fits[r, key] = SimpleNamespace(W=w[:, order], C=(1 + u) * t[:, :, order])
        a = align(fits, ids, CONDITIONS)
        np.testing.assert_allclose(a.paired_cos, 1.0)
        np.testing.assert_allclose(a.loo_cos, 1.0)
        np.testing.assert_allclose(a.W[0, 1], w)
        np.testing.assert_allclose(a.C[:, 1], 2 * a.C[:, 0])
        p, score = match(w, w[:, [1, 2, 0]])
        np.testing.assert_equal(p, [2, 0, 1])
        np.testing.assert_allclose(score, 1)
        self.assertTrue(np.all(assignment_gap(w, w[:, [1, 2, 0]], p) > 0.1))

    def test_label_swap_does_not_change_matching_basis(self):
        rng = np.random.default_rng(139)
        ids = ["a", "b", "c", "d"]
        f = {}
        for rid in ids:
            for cond in CONDITIONS:
                w, c = normalize(self.W + rng.uniform(0, 0.08, self.W.shape), self.C)
                order = rng.permutation(3)
                f[rid, cond] = SimpleNamespace(W=w[:, order], C=c[:, :, order])
        g = dict(f)
        g["a", "Pre"], g["a", "Post"] = g["a", "Post"], g["a", "Pre"]
        a, b = align(f, ids, CONDITIONS), align(g, ids, CONDITIONS)
        np.testing.assert_allclose(a.ref, b.ref)
        np.testing.assert_allclose(a.W[1:], b.W[1:])
        np.testing.assert_allclose(a.W[0, 0], b.W[0, 1])
        np.testing.assert_allclose(a.C[0, 1], b.C[0, 0])

    def test_holdout(self):
        f = fit(self.x, 3, self.cfg)
        details = cycle_stability(self.x, f, self.cfg)
        self.assertEqual(len(details), 4)
        for cs, score, err in details:
            self.assertFalse(err)
            self.assertGreater(score, 99.0)
            self.assertTrue(np.all((cs >= 0) & (cs <= 1)))

    def test_temporal_and_circular_center(self):
        C = np.column_stack(
            [
                1.0 - np.abs(PHASE - 50) / 50,
                np.ones(101),
                np.exp(-((np.minimum(PHASE, 100 - PHASE) / 6) ** 2)),
            ]
        )
        a = temporal(C)
        self.assertAlmostEqual(a["mean_C"][0], 0.5)
        self.assertAlmostEqual(a["above_half_pct"][0], 50)
        self.assertAlmostEqual(a["above_half_pct"][1], 100)
        self.assertTrue(np.isnan(a["circular_center_pct"][1]))
        self.assertAlmostEqual(
            min(a["circular_center_pct"][2], 100 - a["circular_center_pct"][2]), 0.0
        )
        v, t = phase_summary(C, 33.3)
        np.testing.assert_allclose(v * 33.3 + t * 66.7, 100 * a["mean_C"])
        with self.assertRaises(ValueError):
            phase_summary(C, 101.0)


class Inference(unittest.TestCase):
    def test_exact_dynamic_algorithm(self):
        for d in ([0, 0, 0], [-3, 4, 0, 1, -1], [1, 1, 1, 1, 1], [-1, 2, 0, 3, 7, 2, -5, -1, 2, 0]):
            truth = np.mean(
                [abs(np.dot(sign, d)) >= abs(sum(d)) for sign in product((-1, 1), repeat=len(d))]
            )
            self.assertAlmostEqual(exact_k(d), truth)
        self.assertAlmostEqual(exact_k([1] * 30), 2 / 2**30)

    def test_holm(self):
        np.testing.assert_allclose(holm([0.03, 0.01, 0.9, 0.02]), [0.06, 0.04, 0.9, 0.06])

    def test_drop_no_pairs_or_repeats(self):
        x = np.ones((4, 4))
        p = primary(x, 2 * x, Config(bootstraps=40))
        self.assertEqual(p[0]["n_pairs"], 4)
        self.assertEqual(p[0]["delta_mean"], 1)
        self.assertEqual(p[0]["p_exact"], 0.125)
        self.assertEqual(p[0]["p_holm"], 0.5)
        self.assertTrue(np.isnan(p[0]["dz"]))
        self.assertTrue(all(r["p_exact"] == 1 for r in primary(x, x, Config(bootstraps=40))))
        with self.assertRaises(ValueError):
            primary(x[:1], x[:1], Config())
        with self.assertRaises(ValueError):
            primary(x, x[:3], Config())

    def test_max_adjustment_exact_reference(self):
        d = np.array([[4.0, 0, 1], [1, 0, -1], [1, 0, -2], [3, 0, 4]])
        raw, adj, method, num = simultaneous(d, Config())
        self.assertEqual(method, "exact")
        norm = np.array([np.linalg.norm(d[:, 0]), 1.0, np.linalg.norm(d[:, 2])])
        ref = np.array([np.abs(np.dot(s, d)) / norm for s in product((-1, 1), repeat=4)])
        val = abs(d.sum(0)) / norm
        np.testing.assert_allclose(raw, (ref >= val - 1e-12).mean(0))
        np.testing.assert_allclose(adj, (ref.max(1)[:, None] >= val - 1e-12).mean(0))
        self.assertEqual(num, 16)

    def test_monte_carlo_reproducible(self):
        rng = np.random.default_rng(419)
        d = rng.normal(size=(30, 20))
        cfg = Config(bootstraps=101, permutations=499)
        p, adj, method, draws = simultaneous(d, cfg)
        self.assertEqual(method, "MC_plus_one")
        self.assertTrue(np.all(adj >= p) and np.min(p) >= 1 / (1 + draws))
        np.testing.assert_allclose(p, simultaneous(-d, cfg)[0])
        scalars, curves = secondary(np.zeros_like(d), d, cfg, 5)
        self.assertEqual((len(scalars), len(curves)), (5, 15))
        self.assertAlmostEqual(scalars[1]["delta_mean"], d[:, 1].mean())
