"""Analytic, temporal-neighbor, and no-NG fitting checks for continuous TE."""
import copy
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import digamma
import yaml

from continuous_joint_te import estimator_inputs, ksg_cmi, pair_inputs, prepare_continuous, separate_conditioning_counterexample
from diagnose_joint_envelope_te import ROOT
from evaluate_envelope_refinement import get_p4, prepare_fixture


class ContinuousJointTests(unittest.TestCase):
    def test_no_exclusion_matches_installed_idtxl(self):
        sys.path.insert(0, str(ROOT / "IDTxl"))
        from idtxl.estimators_python import PythonKraskovCMI
        rng = np.random.default_rng(12111)
        x, z, e = [rng.normal(size=(600, 2)) for _ in range(3)]
        y = .7 * x + e
        expected = PythonKraskovCMI({"kraskov_k": 4, "normalise": False, "num_threads": 1, "rng_seed": 31}).estimate(var1=x, var2=y, conditional=z)
        self.assertAlmostEqual(ksg_cmi(x, y, z, seed=31)["cmi_nats"], expected, places=12)

    def test_temporal_exclusion_matches_brute_force_all_spaces(self):
        rng = np.random.default_rng(12112)
        x, y, z = [rng.normal(size=(80, 2)) for _ in range(3)]
        actual = ksg_cmi(x, y, z, theiler=4, seed=32)["cmi_nats"]
        noise = np.random.default_rng(32)
        x, y, z = [a + noise.normal(0, 1e-8, a.shape) for a in (x, y, z)]
        allowed = np.abs(np.arange(80)[:, None] - np.arange(80)[None, :]) > 4
        distances = cdist(np.column_stack([x, y, z]), np.column_stack([x, y, z]), metric="chebyshev")
        radius = np.partition(np.where(allowed, distances, np.inf), 3, axis=1)[:, 3]
        counts = []
        for a in (z, np.column_stack([x, z]), np.column_stack([y, z])):
            counts.append(np.sum((cdist(a, a, metric="chebyshev") < radius[:, None]) & allowed, axis=1))
        expected = float(digamma(4) + np.mean(digamma(counts[0] + 1) - digamma(counts[1] + 1) - digamma(counts[2] + 1)))
        self.assertAlmostEqual(actual, expected, places=12)

    def test_gaussian_information_and_independent_control(self):
        rng = np.random.default_rng(12113)
        x, z, e = [rng.normal(size=(3500, 1)) for _ in range(3)]
        value = ksg_cmi(x, .8 * x + .5 * e, z, theiler=20, seed=33)["cmi_nats"]
        self.assertAlmostEqual(value, .5 * np.log(3.56), delta=.09)
        self.assertAlmostEqual(ksg_cmi(x, e, z, theiler=20, seed=33)["cmi_nats"], 0., delta=.06)

    def test_times_and_eligibility_are_explicit(self):
        x = np.random.default_rng(12114).normal(size=(30, 1))
        empty = np.empty((30, 0))
        a = ksg_cmi(x, x[::-1], empty, seed=34)["cmi_nats"]
        b = ksg_cmi(x, x[::-1], empty, times=np.arange(30) * 3, theiler=2, seed=34)["cmi_nats"]
        self.assertEqual(a, b)
        with self.assertRaisesRegex(ValueError, "eligible"):
            ksg_cmi(x, x[::-1], empty, theiler=30)

    def test_summed_or_averaged_bivariate_terms_are_not_joint_te(self):
        example = separate_conditioning_counterexample()
        self.assertAlmostEqual(example["joint_cmi_nats"], 0., places=12)
        self.assertAlmostEqual(example["sum_nats"], 3 * np.log(2), places=12)
        self.assertAlmostEqual(example["average_nats"], np.log(2), places=12)

    def test_history_preparation_bypasses_ng_and_matches_pre_symbol_inputs(self):
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        data, training, _, _, _, _, metadata, _, _ = prepare_fixture("native_envelope_edge", 12115, config)
        p4 = get_p4()
        with patch.object(p4, "symbolise_multivariate_amplitude", side_effect=AssertionError("NG must not be called")):
            prepared = prepare_continuous(data, training, config, p4, native=True)
        np.testing.assert_array_equal(prepared["history_lags"], metadata["history_lags"])
        np.testing.assert_array_equal(prepared["amplitudes"], metadata["amplitudes"])
        self.assertEqual(prepared["tau"], metadata["embedding_delay"])
        pair = pair_inputs(prepared, 0, 1)
        self.assertEqual(pair["keep_target"], [0])
        self.assertEqual(pair["pca"]["rank"], 6)
        changed = copy.deepcopy(prepared)
        changed["vectors"][1] *= 100
        second = pair_inputs(changed, 0, 1)
        np.testing.assert_array_equal(pair["pca"]["loading"], second["pca"]["loading"])
        for mode, n_z in (("full", 6), ("pca2", 2), ("pca3", 3)):
            x, y, context = estimator_inputs(pair, mode)
            self.assertEqual(context.shape[1], 2 + n_z)
            self.assertEqual(y.shape[1], 1)
        surrogate = np.exp(np.random.default_rng(12116).normal(0, .3, data.shape[1]))
        x1, y1, c1 = estimator_inputs(pair, "full")
        x2, y2, c2 = estimator_inputs(pair, "full", target_envelope=surrogate)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(c1[:, 2:], c2[:, 2:])
        self.assertFalse(np.array_equal(y1, y2))
        self.assertFalse(np.array_equal(c1[:, :2], c2[:, :2]))


if __name__ == "__main__":
    unittest.main()
