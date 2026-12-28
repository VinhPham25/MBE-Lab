"""Invariants that separate representation, histories, coverage and classifier changes."""
import unittest

import numpy as np
from scipy.signal import hilbert

from real_data_te.run_representation_comparison import (
    KINDS, N, PAIRS, START, bootstrap, estimator_inputs, ksg_cmi, make_pair, profiles, represented,
)
from real_data_te.audit_representation_inputs import subject_config


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(784)
        self.ev, self.tr = rng.normal(size=(2, 5, N))

    def test_sign_and_hilbert_match_actual_waveforms(self):
        np.testing.assert_array_equal(represented(self.ev, "signed"), self.ev)
        np.testing.assert_array_equal(represented(self.ev, "envelope"), abs(hilbert(self.ev, axis=1)))
        self.assertTrue((represented(self.ev, "signed") < 0).any())

    def test_physical_rows_and_offsets_match_every_representation_and_roi_scope(self):
        for count in (3, 4, 5):
            for kind in KINDS:
                for gap in (1, 25):
                    p = make_pair(self.ev[:count], self.tr[:count], kind, gap, 0, 1, 50)
                    a = represented(self.ev[:count], kind)
                    t = np.arange(START, N)
                    np.testing.assert_array_equal(p["times"], t)
                    np.testing.assert_array_equal(p["x"], np.column_stack([a[0, t - 50], a[0, t - 75]]))
                    np.testing.assert_array_equal(p["yp"], np.column_stack([a[1, t - gap], a[1, t - gap - 25]]))
                    np.testing.assert_array_equal(p["z"][:, 0], a[2, t - gap])
                    self.assertEqual(sum(x.shape[1] for x in estimator_inputs(p, "full", scalar_future=True)), 2 * count + 1)

    def test_transforms_are_fit_on_training_only(self):
        a = make_pair(self.ev, self.tr, "signed", 25, 0, 1, 50)
        b = make_pair(self.ev * 10 + 9, self.tr, "signed", 25, 0, 1, 50)
        for key in ("mean", "loading", "scale"):
            np.testing.assert_array_equal(a["pca"][key], b["pca"][key])
        xa = estimator_inputs(a, "full", scalar_future=True)[0]
        xb = estimator_inputs(b, "full", scalar_future=True)[0]
        expected = (b["x"] - a["xt"].mean(0)) / a["xt"].std(0)
        np.testing.assert_allclose(xb, expected)
        self.assertGreater(np.std(xb), 5 * np.std(xa))
        with self.assertRaisesRegex(ValueError, "Disjoint"):
            make_pair(self.ev, self.ev, "signed", 25, 0, 1, 50)

    def test_exclusion_failure_is_not_capped(self):
        p = make_pair(self.ev, self.tr, "signed", 25, 0, 1, 10000)
        x, y, z = estimator_inputs(p, "full", scalar_future=True)
        with self.assertRaisesRegex(ValueError, "Insufficient eligible"):
            ksg_cmi(x, y, z, k=4, theiler=10000, times=p["times"])

    def test_pairwise_coverage_and_two_trial_rule_never_fill_missing_values(self):
        rows = [dict(subject="a", trial=t, scope="available", gap=25, representation=k,
                     pair=pi, te=float(t)) for t in (1, 2) for k in KINDS for pi in range(20)]
        rows[0]["te"] = None
        mat, cols, cov = profiles(rows, ["a", "absent"], "available", 25, 2)
        self.assertTrue(np.isnan(mat["signed"][0, 0]))
        self.assertTrue(np.isnan(mat["envelope"][0, 0]))
        np.testing.assert_array_equal(mat["signed"][0, 1:], np.full(19, 1.5))
        self.assertEqual(cov[0]["paired_features"], 19)
        self.assertFalse(cov[1]["included"])
        self.assertTrue(np.isnan(mat["signed"][1]).all())

    def test_bootstrap_is_paired_and_uses_half_credit_for_ties(self):
        result = bootstrap(np.array([0, 0, 1, 1]), np.array([0., 0., 1., 1.]), np.zeros(4))
        self.assertEqual(result["signed_ci95"], [1., 1.])
        self.assertEqual(result["envelope_ci95"], [.5, .5])
        self.assertEqual(result["difference_ci95"], [.5, .5])

    def test_subject_input_routing_preserves_corrected_and_unaffected_inputs(self):
        corrected, _ = subject_config("R3")
        original, _ = subject_config("A1")
        self.assertIn("short_channel_fix", corrected["paths"]["processed_root"])
        self.assertNotIn("short_channel_fix", original["paths"]["processed_root"])
        self.assertEqual(len(PAIRS), 20)


if __name__ == "__main__":
    unittest.main()
