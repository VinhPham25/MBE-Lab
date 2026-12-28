"""Scientific invariants for the focused audit; no production behavior changes."""
import unittest
import numpy as np

from simulation.investigate_existing_benchmarks import within_fold_auc
from simulation.run_duration_diagnostic import recordings
from injection.run_history_calibration import History, history_pair, matrices


class InvestigationTests(unittest.TestCase):
    def test_counterfactual_preserves_every_non_target_roi_and_recording_length(self):
        for setting in ("clean", "realistic"):
            tr0, ev0, lag0 = recordings(9991, setting, 0.)
            tr1, ev1, lag1 = recordings(9991, setting, 1.)
            self.assertEqual(lag0, lag1)
            self.assertEqual(tr0.shape, (5, 5000))
            self.assertFalse(np.array_equal(tr0, ev0))
            for zero, edge in ((tr0, tr1), (ev0, ev1)):
                np.testing.assert_array_equal(zero[[0, 1, 2, 4]], edge[[0, 1, 2, 4]])
                self.assertGreater(np.std(zero[3] - edge[3]), .01)

    def test_mapped_source_and_histories_use_the_documented_physical_rows(self):
        tr, ev, lag = recordings(9992, "realistic", 1.)
        order = [4, 3, 0, 1, 2]
        for n in (1351, 5000):
            for depth in (1, 2):
                for gap in (1, 25):
                    p = history_pair(ev[order, :n], tr[order, :n], History("test", depth, True, gap), lag)
                    times = np.arange(325, n)
                    np.testing.assert_array_equal(p["times"], times)
                    np.testing.assert_array_equal(p["x"][:, 0], ev[4, times - lag])
                    np.testing.assert_array_equal(p["yp"][:, 0], ev[3, times - gap])
                    self.assertEqual(sum(a.shape[1] for a in matrices(p)[0]), 5 * depth + 1)

    def test_shared_fold_concordance_avoids_cross_fold_intercept_ranking(self):
        y = np.array([1] * 7 + [0] * 6)
        value, repeats = within_fold_auc(np.ones((13, 2)), y)
        self.assertEqual(value, .5)
        self.assertEqual(len(repeats), 10)
        value, _ = within_fold_auc((2 * y - 1)[:, None], y)
        self.assertEqual(value, 1.)


if __name__ == "__main__":
    unittest.main()
