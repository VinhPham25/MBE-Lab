"""Alignment, conditional-null and inference checks for history diagnostics."""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.run_history_calibration import (
    HISTORIES, clopper_pearson, fit_signed_null, history_pair, matrices,
    null_target, predictability, signed_ar, upper_tail_p,
)


class HistoryCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(804)
        self.training = rng.normal(size=(5, 1351))
        self.evaluation = rng.normal(size=(5, 1351))

    def test_dimensions_and_time_rows_match_across_histories(self):
        times = None
        for history in HISTORIES:
            pair = history_pair(self.evaluation, self.training, history, 50)
            ev, tr = matrices(pair)
            expected = { (1, False): 3, (2, False): 5, (1, True): 6, (2, True): 11 }
            self.assertEqual(sum(x.shape[1] for x in ev), expected[(history.depth, history.others)])
            np.testing.assert_array_equal(pair["x"][:, 0], self.evaluation[0, pair["times"] - 50])
            np.testing.assert_array_equal(pair["yp"][:, 0], self.evaluation[1, pair["times"] - history.gap])
            self.assertTrue(history.gap <= 50)
            if times is not None:
                np.testing.assert_array_equal(pair["times"], times)
            times = pair["times"]
            self.assertEqual(ev[1].shape[1], 1)

    def test_null_rebuilds_target_future_and_history_but_preserves_source_and_drivers(self):
        for history in HISTORIES:
            pair = history_pair(self.evaluation, self.training, history, 50)
            original, training = matrices(pair)
            target = np.arange(1351, dtype=float) / 100
            null, null_training = matrices(pair, target)
            np.testing.assert_array_equal(original[0], null[0])
            for a, b in zip(training, null_training):
                np.testing.assert_array_equal(a, b)
            if history.others:
                np.testing.assert_array_equal(original[2][:, history.depth:], null[2][:, history.depth:])
            expected = (target[pair["times"]] - pair["yt"][:, 0].mean()) / pair["yt"][:, 0].std()
            np.testing.assert_allclose(null[1][:, 0], expected)
            yp = pair["ypt"][:, 0]
            expected_past = (target[pair["times"] - history.gap] - yp.mean()) / yp.std()
            np.testing.assert_allclose(null[2][:, 0], expected_past)

    def test_signed_null_keeps_the_declared_dynamic_law(self):
        params = dict(intercept=.3, autoregression=.9, drivers=[.25, 0., 0.], sigma=0.)
        values = null_target(self.evaluation, params, np.random.default_rng(1))
        expected = .9 * values[:-1] + .3 + .25 * self.evaluation[2, :-1]
        np.testing.assert_allclose(values[1:], expected)

    def test_fitted_signed_null_recovers_training_parameters(self):
        training = signed_ar(25, n=5000, shared=True)
        params = fit_signed_null(training)
        self.assertLess(abs(params["autoregression"] - .9), .05)
        self.assertLess(abs(params["drivers"][0] - .25), .06)
        self.assertLess(abs(params["sigma"] - .5), .04)

    def test_prediction_scores_use_held_out_errors_and_allow_negative_r2(self):
        pair = history_pair(self.evaluation, self.training, HISTORIES[3], 50)
        ev, tr = matrices(pair)
        result = predictability(ev, tr, 2)
        self.assertTrue(np.isfinite(result["source_log_mse_gain"]))
        self.assertAlmostEqual(result["source_log_mse_gain"],
                               np.log(result["conditioned_mse"] / result["full_mse"]))

    def test_plus_one_p_and_binomial_uncertainty(self):
        self.assertEqual(upper_tail_p(2., np.zeros(39)), .025)
        self.assertEqual(upper_tail_p(0., np.zeros(39)), 1.)
        lo, hi = clopper_pearson(5, 100)
        self.assertLess(lo, .05)
        self.assertGreater(hi, .05)
        with self.assertRaises(ValueError):
            upper_tail_p(1., [np.nan])


if __name__ == "__main__":
    unittest.main()
