"""Proof that diagnostic controls preserve production alignment and null recursion."""
import copy
import logging
import unittest

import numpy as np
import yaml

from diagnose_joint_envelope_te import (
    ROOT, TE, ContinuousReference, acf, digest, fixture, native_fixture, normalize,
    pair_view, prepare, reduced_fit, reference_lags, simulate_reduced,
)
from validate_te_toy import load_module
from conditional_te import lag_profiles
from joint_history_te import target_bootstrap_pair

logging.disable(logging.CRITICAL)
p4 = load_module("diagnostic_test_p4", TE / "phase_4/14_amplitude_dste.py")


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        cls.u_max = cls.config["stage_e_transfer_entropy"]["signal"]["u_max"]
        cls.evaluation = native_fixture(6901, 1351)[0]
        cls.train = native_fixture(106901, 1351)[0]
        cls.meta, cls.train_vectors, cls.test_vectors = prepare(
            "native_envelope_edge", cls.train, cls.evaluation, cls.config, p4)

    def test_native_channel_has_known_variance_and_independent_training(self):
        x, truth, _, info = native_fixture(6902, 100000)
        logs = np.log(x)
        noise = logs[1, 25:] - .8 * logs[0, :-25]
        self.assertAlmostEqual(np.var(noise), .15 ** 2, delta=.001)
        self.assertAlmostEqual(np.corrcoef(logs[0, :-25], noise)[0, 1], 0., delta=.015)
        self.assertEqual(int(truth.sum()), 1)
        self.assertAlmostEqual(info["population_scalar_te_nats"], .5 * np.log(3.56))
        self.assertNotEqual(digest(self.train), digest(self.evaluation))
        self.assertEqual(self.meta["history_training_sha256"], digest(self.train))

    def test_learned_pair_exactly_matches_production_conditioners(self):
        view, arrays, _ = pair_view(self.meta, self.train_vectors, self.test_vectors,
                                   0, 1, self.meta["history_lags"], self.u_max)
        for actual, rebuilt in zip(self.meta["conditioner_symbols_per_pair"][0, 1],
                                   view["conditioner_symbols_per_pair"][0, 1]):
            np.testing.assert_array_equal(actual, rebuilt)
        span = self.meta["embedding_delay"] * (self.meta["embedding_dimension"] - 1)
        expected = self.meta["amplitudes"][0, arrays["t"] + span - self.meta["history_lags"][0, 1]]
        np.testing.assert_allclose(arrays["x"][:, 0], expected)

    def test_known_histories_refit_training_only_without_mutating_learned(self):
        original = self.meta["history_lags"].copy()
        lags = reference_lags("chain", original)
        self.assertEqual(lags[0, 2], 50)
        self.assertEqual(lags[1, 2], 25)
        _, _, first = pair_view(self.meta, self.train_vectors, self.test_vectors, 0, 2, lags, self.u_max)
        changed = [a * 100 + 17 for a in self.test_vectors]
        _, _, second = pair_view(self.meta, self.train_vectors, changed, 0, 2, lags, self.u_max)
        np.testing.assert_array_equal(first["feature_loadings"], second["feature_loadings"])
        np.testing.assert_array_equal(first["feature_mean"], second["feature_mean"])
        np.testing.assert_array_equal(self.meta["history_lags"], original)

    def test_reconstructed_bootstrap_is_identical_to_production(self):
        params = copy.deepcopy(self.config["stage_e_transfer_entropy"]["phase_4"]["ete"])
        params["n_surrogates"] = 19
        result = target_bootstrap_pair(self.meta, 0, 1, params, self.u_max, 456)
        fit = reduced_fit(self.meta, 0, 1, self.u_max)
        self.assertEqual(fit["order"], result["model"]["order"])
        self.assertAlmostEqual(fit["radius"], result["model"]["spectral_radius"])
        simulated = simulate_reduced(self.meta, 1, fit, 19, 456)
        amplitudes = normalize(np.exp(simulated * self.meta["log_envelope_std"][1]
                                      + self.meta["log_envelope_mean"][1]))
        tau, d = self.meta["embedding_delay"], self.meta["embedding_dimension"]
        span = (d - 1) * tau
        vectors = np.stack([amplitudes[:, span - j * tau:amplitudes.shape[1] - j * tau]
                            for j in range(d)], axis=-1)
        symbols = np.argmin(((vectors[:, :, None, :] - self.meta["codebook"][None, None, :, :]) ** 2).sum(axis=-1), axis=2)
        null = lag_profiles(self.meta["symbol_seqs"][0], symbols,
                            self.meta["conditioner_symbols_per_pair"][0, 1], self.meta["k0"],
                            [self.meta["history_lags"][0, 1]], "target", target_start=self.u_max)[:, 0]
        np.testing.assert_array_equal(null, result["null_distribution"])

    def test_continuous_reference_resolves_analytic_iid_channel(self):
        reference = ContinuousReference()
        if reference.estimator is None:
            self.skipTest("IDTxl Python KSG unavailable")
        rng = np.random.default_rng(6903)
        x, z, noise = [rng.normal(size=(6000, 1)) for _ in range(3)]
        dependent = reference.estimate(x, .8 * x + .5 * noise, z, seed=6903)
        independent = reference.estimate(x, noise, z, seed=6903)
        self.assertAlmostEqual(dependent, .5 * np.log(3.56), delta=.09)
        self.assertAlmostEqual(independent, 0., delta=.06)


if __name__ == "__main__":
    unittest.main()
