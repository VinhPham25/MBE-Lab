"""Checks of known controls and research-candidate fitting boundaries."""
import copy
import unittest

import numpy as np
import yaml

from diagnose_joint_envelope_te import ROOT, pair_view, prepare
from envelope_refinement import (
    adaptive_simulation, control_fixture, fit_mean, history_rows,
    polynomial_features, predictive_conditioners, quadratic_information,
)
from evaluate_envelope_refinement import get_p4


class EnvelopeRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        cls.u_max = cls.config["stage_e_transfer_entropy"]["signal"]["u_max"]
        cls.train = control_fixture("native_nonlinear_common", 117777, 1351)[0]
        cls.data, _, _, _, cls.oracle = control_fixture("native_nonlinear_common", 17777, 1351)
        cls.meta, tr, ev = prepare("native_envelope_control", cls.train, cls.data, cls.config, get_p4())
        lags = cls.meta["history_lags"].copy()
        lags[0, 1] = 1
        lags[2:, 1] = 25
        cls.meta, _, _ = pair_view(cls.meta, tr, ev, 0, 1, lags, cls.u_max)

    def test_common_cause_is_observable_and_conditional_noise_independent(self):
        for case in ("native_observed_common", "native_nonlinear_common", "native_variance_common"):
            data, _, _, _, oracle = control_fixture(case, 17778, 50000)
            logs = np.log(data)
            g = (logs[2] - logs[3]) / .09
            if case == "native_variance_common":
                np.testing.assert_allclose(oracle["sd"][25:], .15 * np.exp(.4 * g[:-25]), atol=1e-12)
            else:
                mean = .24 * (g[:-25] ** 2 - 1 if case == "native_nonlinear_common" else g[:-25])
                np.testing.assert_allclose(oracle["mean"][25:], mean, atol=1e-12)
            noise = (logs[1] - oracle["mean"]) / oracle["sd"]
            self.assertAlmostEqual(float(np.var(noise)), 1., delta=.03)
            self.assertAlmostEqual(float(np.corrcoef(noise[25:], logs[0, 24:-1])[0, 1]), 0., delta=.025)

    def test_quadrature_reference_converges(self):
        a, b = quadratic_information(100), quadratic_information(160)
        self.assertGreater(a, .6)
        self.assertLess(abs(a - b), .0003)

    def test_whitening_retains_low_variance_cancellation_direction(self):
        rng = np.random.default_rng(17779)
        u, g = rng.normal(size=(2, 4000))
        z = np.column_stack([u + .015 * g, u - .015 * g])
        features, state = polynomial_features(z)
        coef = np.linalg.solve(features.T @ features + np.eye(features.shape[1]), features.T @ (g ** 2 - 1))
        error = np.mean((features @ coef - (g ** 2 - 1)) ** 2)
        self.assertLess(error, .002)
        self.assertEqual(state["whitening"].shape, (2, 2))

    def test_predictive_scores_do_not_fit_evaluation_target(self):
        a, state_a = predictive_conditioners(self.meta, np.log(self.train), np.log(self.data), 0, 1, self.u_max)
        modified = np.log(self.data)
        modified[1] = modified[1] * 200 + 77
        b, state_b = predictive_conditioners(self.meta, np.log(self.train), modified, 0, 1, self.u_max)
        np.testing.assert_array_equal(state_a["mean_coef"], state_b["mean_coef"])
        np.testing.assert_array_equal(state_a["variance_coef"], state_b["variance_coef"])
        self.assertEqual(len(a["conditioner_symbols_per_pair"][0, 1]), 2)
        for x, y in zip(a["conditioner_symbols_per_pair"][0, 1], b["conditioner_symbols_per_pair"][0, 1]):
            np.testing.assert_array_equal(x, y)

    def test_reduced_model_excludes_source_and_recovers_known_mean(self):
        fit = fit_mean(np.log(self.train), self.meta, 0, 1, self.u_max)
        t, z = history_rows(np.log(self.data), self.meta, 0, 1, self.u_max)
        f, _ = polynomial_features(z, fit["state"])
        own = np.column_stack([np.log(self.data[1, t - j]) for j in range(1, fit["order"] + 1)])
        prediction = np.column_stack([np.ones(len(t)), f, own]) @ fit["coef"]
        self.assertLess(float(np.mean((prediction - self.oracle["mean"][t]) ** 2)), .004)
        modified = np.log(self.train)
        modified[0] *= 100
        other = fit_mean(modified, self.meta, 0, 1, self.u_max)
        np.testing.assert_array_equal(fit["coef"], other["coef"])

    def test_adaptive_simulation_is_repeatable_finite_and_source_invariant(self):
        a, diagnostics = adaptive_simulation(self.meta, np.log(self.data), 0, 1, self.u_max, 19, 19)
        modified = np.log(self.data)
        modified[0] = 1000
        b, _ = adaptive_simulation(self.meta, modified, 0, 1, self.u_max, 19, 19)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(diagnostics["arch_alpha"], .98)
        self.assertLess(diagnostics["spectral_radius"], 1.)


if __name__ == "__main__":
    unittest.main()
