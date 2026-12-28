"""Small logic/regression tests for the isolated nonlinear-mean candidate."""
import copy
import pickle
import unittest

import numpy as np
import yaml

from diagnose_joint_envelope_te import ROOT
from envelope_refinement import simulated_pair
from evaluate_envelope_refinement import prepare_fixture, reference_view
from joint_history_te import target_bootstrap_pair
from nonlinear_mean_te import (
    _baseline_fit, _correction_residual_df, _simulate_fit,
    compute_nonlinear_mean_pair, fit_nonlinear_mean,
)


class NonlinearMeanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        cls.u_max = cls.config["stage_e_transfer_entropy"]["signal"]["u_max"]
        values = prepare_fixture("native_nonlinear_common", 10111, cls.config)
        cls.data, cls.train, _, _, _, cls.oracle, meta, tr, ev = values
        cls.meta, _ = reference_view("native_nonlinear_common", meta, tr, ev, 0, 1, cls.u_max)
        cls.params = copy.deepcopy(cls.config["stage_e_transfer_entropy"]["phase_4"]["ete"])
        cls.params["n_surrogates"] = 19

    def test_linear_reference_matches_production_null_exactly(self):
        for case, seed in (("native_nonlinear_common", 10111), ("independent_slow_ar", 10112)):
            _, _, _, _, _, _, meta, tr, ev = prepare_fixture(case, seed, self.config)
            meta, _ = reference_view(case, meta, tr, ev, 0, 1, self.u_max)
            fit = _baseline_fit(meta, 0, 1, self.u_max)
            draws = _simulate_fit(meta, fit, 1, 19, 712)
            reference = simulated_pair(meta, 0, 1, draws, self.u_max)
            production = target_bootstrap_pair(meta, 0, 1, self.params, self.u_max, 712)
            np.testing.assert_array_equal(reference["null_distribution"], production["null_distribution"])
            self.assertEqual(reference["raw_te"], production["raw_te"])
            self.assertEqual(fit["order"], production["model"]["order"])
            self.assertEqual(fit["block_length"], production["model"]["block_length"])

    def test_known_quadratic_mean_is_recovered_without_changing_ar(self):
        baseline = _baseline_fit(self.meta, 0, 1, self.u_max)
        candidate = fit_nonlinear_mean(self.meta, self.train, 0, 1, self.u_max, native_envelopes=True)
        np.testing.assert_array_equal(candidate["ar"], baseline["ar"])
        self.assertEqual(candidate["order"], baseline["order"])
        self.assertEqual(candidate["block_length"], baseline["block_length"])
        mu, sd = self.meta["log_envelope_mean"][1], self.meta["log_envelope_std"][1]
        truth = self.oracle["mean"][candidate["t"]]
        baseline_error = np.mean((baseline["baseline_mean"] * sd + mu - truth) ** 2)
        candidate_error = np.mean((candidate["conditional_mean"] * sd + mu - truth) ** 2)
        self.assertGreater(baseline_error, .05)
        self.assertLess(candidate_error, .008)

    def test_residual_df_matches_dense_smoother_and_noise_variance(self):
        rng = np.random.default_rng(10113)
        b = np.column_stack([np.ones(70), rng.normal(size=(70, 4))])
        q = rng.normal(size=(70, 8)) + b[:, 1, None]
        p = b @ np.linalg.pinv(b)
        h = q @ np.linalg.solve(q.T @ q + np.eye(8), q.T)
        residual_map = np.eye(70) - (p + h @ (np.eye(70) - p))
        expected = np.sum(residual_map ** 2)
        actual = _correction_residual_df(b, q)
        self.assertAlmostEqual(actual, expected, places=10)
        noise = rng.normal(size=(70, 800))
        self.assertAlmostEqual(float(np.mean(np.sum((residual_map @ noise) ** 2, axis=0) / actual)), 1., delta=.03)

    def test_source_exclusion_and_input_preservation(self):
        before = pickle.dumps(self.meta)
        original = fit_nonlinear_mean(self.meta, self.train, 0, 1, self.u_max, native_envelopes=True)
        changed = copy.deepcopy(self.meta)
        changed["log_envelopes"][0] = 1000
        other = fit_nonlinear_mean(changed, self.train, 0, 1, self.u_max, native_envelopes=True)
        np.testing.assert_array_equal(original["correction"], other["correction"])
        np.testing.assert_array_equal(original["residual"], other["residual"])
        self.assertEqual(before, pickle.dumps(self.meta))

    def test_feature_basis_uses_training_only(self):
        first = fit_nonlinear_mean(self.meta, self.train, 0, 1, self.u_max, native_envelopes=True)
        changed = copy.deepcopy(self.meta)
        changed["log_envelopes"][1] = .8 * changed["log_envelopes"][1] + .25
        second = fit_nonlinear_mean(changed, self.train, 0, 1, self.u_max, native_envelopes=True)
        for key in first["feature_state"]:
            np.testing.assert_array_equal(first["feature_state"][key], second["feature_state"][key])

    def test_unverified_training_is_rejected(self):
        bad = copy.deepcopy(self.meta)
        bad["history_training_independent"] = False
        with self.assertRaisesRegex(ValueError, "Independent"):
            fit_nonlinear_mean(bad, self.train, 0, 1, self.u_max, native_envelopes=True)
        wrong = self.train.copy()
        wrong[0, 0] += 1e-9
        with self.assertRaisesRegex(ValueError, "does not match"):
            fit_nonlinear_mean(self.meta, wrong, 0, 1, self.u_max, native_envelopes=True)

    def test_deterministic_inference_and_original_ete_conventions(self):
        before = pickle.dumps(self.meta)
        a = compute_nonlinear_mean_pair(self.meta, self.train, 0, 1, self.params, self.u_max, 713, native_envelopes=True)
        b = compute_nonlinear_mean_pair(self.meta, self.train, 0, 1, self.params, self.u_max, 713, native_envelopes=True)
        np.testing.assert_array_equal(a["null_distribution"], b["null_distribution"])
        self.assertFalse(a["fallback"])
        self.assertEqual(a["p_value"], (1 + np.count_nonzero(a["null_distribution"] >= a["raw_te"])) / 20)
        median = dict(self.params, floor_estimator="median", clip_negative=True)
        c = compute_nonlinear_mean_pair(self.meta, self.train, 0, 1, median, self.u_max, 713, native_envelopes=True)
        self.assertEqual(c["ete"], max(0., c["raw_te"] - float(np.median(c["null_distribution"]))))
        self.assertEqual(before, pickle.dumps(self.meta))
        with self.assertRaisesRegex(ValueError, "upper-tail"):
            compute_nonlinear_mean_pair(self.meta, self.train, 0, 1, dict(self.params, p_value_alternative="less"),
                                        self.u_max, 713, native_envelopes=True)


if __name__ == "__main__":
    unittest.main()
