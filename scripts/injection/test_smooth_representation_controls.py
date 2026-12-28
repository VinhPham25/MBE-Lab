"""Scientific invariants for smooth representation/null diagnostics."""
import unittest

import numpy as np
from scipy.signal import hilbert

from injection.run_history_calibration import history_pair, matrices
from injection.run_smooth_representation_controls import (
    AR, HISTORY, LAG, N, fit_target, gaussian_truth, observe, oracle_parameters,
    recordings, represent, simulate_target, spectral_radius,
)


class SmoothControlTests(unittest.TestCase):
    def test_independent_trials_and_paired_unchanged_source_drivers(self):
        tr, _ = recordings(920, 0., 0)
        ev, _ = recordings(920, 0., 1)
        edge, _ = recordings(920, .006, 0)
        self.assertFalse(np.array_equal(tr, ev))
        np.testing.assert_array_equal(tr[[0, 2, 3, 4]], edge[[0, 2, 3, 4]])
        self.assertFalse(np.array_equal(tr[1], edge[1]))

    def test_oracle_target_obeys_exact_signed_dynamic_law(self):
        ev, _ = recordings(920, .006, 1)
        params = oracle_parameters()
        innovations = np.random.default_rng(3).normal(size=ev.shape[1])
        target = simulate_target(ev, params, innovations)
        expected = (AR[0] * target[1:-1] + AR[1] * target[:-2] +
                    .001 * ev[2, 1:-1] + params["sigma"] * innovations[2:])
        np.testing.assert_allclose(target[2:], expected, atol=1e-13)
        self.assertAlmostEqual(spectral_radius(AR), .98)
        with self.assertRaisesRegex(ValueError, "stability margin"):
            simulate_target(ev, dict(params, spectral_radius=.997), innovations)

    def test_hilbert_target_rebuilt_with_frozen_training_and_physical_offsets(self):
        tr, tc = recordings(921, 0., 0)
        ev, ec = recordings(921, 0., 1)
        for law in ("waveform", "amplitude"):
            for kind in ("signed", "envelope"):
                training = represent(observe(tr, tc, law)[:, -N:], kind)
                evaluation = represent(observe(ev, ec, law)[:, -N:], kind)
                pair = history_pair(evaluation, training, HISTORY, LAG)
                original, fitted = matrices(pair)
                target = represent(np.sin(np.arange(N) / 50) + 2, kind)
                null, fitted_null = matrices(pair, target)
                np.testing.assert_array_equal(original[0], null[0])
                np.testing.assert_array_equal(original[2][:, 2:], null[2][:, 2:])
                for a, b in zip(fitted, fitted_null):
                    np.testing.assert_array_equal(a, b)
                t = pair["times"]
                np.testing.assert_array_equal(t, np.arange(325, N))
                np.testing.assert_array_equal(pair["x"][:, 0], evaluation[0, t - 50])
                for j in range(2):
                    expected = (target[t - 25 - 25 * j] - pair["ypt"][:, j].mean()) / pair["ypt"][:, j].std()
                    np.testing.assert_allclose(null[2][:, j], expected)

    def test_full_fit_recovers_dynamic_parameters_on_long_held_out_fixture(self):
        # A long fixture checks identifiable parameter recovery, not a power claim.
        from scipy.signal import lfilter
        rng = np.random.default_rng(144)
        size = 50000
        z = rng.normal(size=(3, size))
        x = lfilter([1.], [1., -.7], rng.normal(size=size))
        delayed = np.r_[np.zeros(50), x[:-50]]
        y = lfilter([1.], [1., -.8, .15], .2 * np.r_[0., z[0, :-1]] + .4 * delayed + .3 * rng.normal(size=size))
        fit = fit_target(np.vstack([x, y, z]), full=True)
        np.testing.assert_allclose(fit["ar"], [.8, -.15], atol=.02)
        self.assertAlmostEqual(fit["fitted_source_coefficient"], .4, delta=.01)
        self.assertAlmostEqual(fit["drivers"][0], .2, delta=.01)
        self.assertAlmostEqual(fit["sigma"], .3, delta=.01)

    def test_analytic_waveform_truth_converges(self):
        for coupling in (0., .0015, .006):
            a, b = gaussian_truth(coupling, 5000), gaussian_truth(coupling, 10000)
            self.assertAlmostEqual(a["waveform_cmi_nats"], b["waveform_cmi_nats"], places=9)
            self.assertGreaterEqual(a["waveform_cmi_nats"], -1e-10)
        self.assertGreater(gaussian_truth(.006)["waveform_cmi_nats"], gaussian_truth(0.)["waveform_cmi_nats"])

    def test_population_covariance_agrees_with_long_simulation(self):
        from scipy.signal import lfilter
        from injection.run_smooth_representation_controls import DRIVER_AR, SIGMA, unit_innovation
        rng = np.random.default_rng(8812)
        size = 150000
        z = lfilter([unit_innovation(DRIVER_AR)], np.r_[1., -DRIVER_AR], rng.normal(size=(3, size)), axis=1)
        common = .001 * np.r_[0., z[0, :-1]]
        x = lfilter([1.], np.r_[1., -AR], common + SIGMA * rng.normal(size=size))
        y = lfilter([1.], np.r_[1., -AR], common + .006 * np.r_[np.zeros(50), x[:-50]] + SIGMA * rng.normal(size=size))
        t = np.arange(2000, size)
        context = np.column_stack([np.ones(len(t)), y[t - 25], y[t - 50], z[:, t - 25].T, z[:, t - 50].T])
        full = np.column_stack([context, x[t - 50], x[t - 75]])
        error = lambda a: np.mean((y[t] - a @ np.linalg.lstsq(a, y[t], rcond=None)[0]) ** 2)
        reference = gaussian_truth(.006)
        self.assertAlmostEqual(error(context) / reference["conditional_variance_reduced"], 1., delta=.12)
        self.assertAlmostEqual(error(full) / reference["conditional_variance_full"], 1., delta=.12)

    def test_amplitude_observation_and_representation_are_actual_waveforms(self):
        latent, carrier = recordings(922, 0., 0)
        signal = observe(latent, carrier, "amplitude")
        np.testing.assert_allclose(signal, np.exp(.2 * latent) * carrier)
        envelope = represent(signal[:, -N:], "envelope")
        np.testing.assert_allclose(envelope, np.abs(hilbert(signal[:, -N:], axis=1)))
        self.assertGreater(float(np.mean(signal < 0)), .2)
        self.assertTrue(np.all(envelope >= 0))

    def test_unavailable_test_stays_in_requested_detection_denominator(self):
        from injection.run_smooth_representation_controls import summarize
        common = dict(law="waveform", coupling=.006, representation="signed", null_method="reduced",
                      own_r2=.9, target_f95_hz=.3)
        rows = [dict(common, p_value=.025, observed=.2), dict(common, p_value=None, observed=.3)]
        result = summarize(rows)[0]
        self.assertEqual((result["requested"], result["available"], result["rejected"]), (2, 1, 1))
        self.assertEqual(result["rejection_rate"], 1.)
        self.assertEqual(result["returned_detection_yield"], .5)


if __name__ == "__main__":
    unittest.main()
