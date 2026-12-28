"""Scientific invariants for the paired representation diagnostic."""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from injection.run_representation_pilot import (
    TAU, estimate, fixed_pair, inject_paired, paired_comparison, represent, scaled_matrices,
)
from diagnose_joint_envelope_te import native_fixture


class RepresentationPilotTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(102)
        self.training = rng.normal(size=(5, 1351))
        self.evaluation = rng.normal(size=(5, 1351))

    def test_representation_changes_polarity_information_not_sample_order(self):
        np.testing.assert_array_equal(represent(self.evaluation, "signed"), self.evaluation)
        np.testing.assert_allclose(represent(-self.evaluation, "envelope"),
                                   represent(self.evaluation, "envelope"))

    def test_injection_law_is_frozen_across_different_trial_scales(self):
        evaluation = self.evaluation * np.arange(1, 6)[:, None] + 10
        train, test, gain, _ = inject_paired(self.training, evaluation, 4)
        for original, injected in ((self.training, train), (evaluation, test)):
            expected = original[1, 50:] + gain * (original[0, :-50] - self.training[0].mean())
            np.testing.assert_allclose(injected[1, 50:], expected)
            np.testing.assert_array_equal(injected[[0, 2, 3, 4]], original[[0, 2, 3, 4]])
        train, test, _, _ = inject_paired(self.training, evaluation, 0)
        np.testing.assert_array_equal(train, self.training)
        np.testing.assert_array_equal(test, evaluation)

    def test_histories_have_exact_physical_offsets_without_future_context(self):
        for kind in ("signed", "envelope"):
            pair = fixed_pair(self.evaluation, self.training, kind, 0, 1, 50, 25)
            data, times = represent(self.evaluation, kind), pair["times"]
            np.testing.assert_array_equal(pair["x"][:, 0], data[0, times - 50])
            np.testing.assert_array_equal(pair["x"][:, 1], data[0, times - 50 - TAU])
            np.testing.assert_array_equal(pair["y"][:, 0], data[1, times])
            np.testing.assert_array_equal(pair["yp"][:, 0], data[1, times - 1])
            np.testing.assert_array_equal(pair["z"][:, 0], data[2, times - 1])
            evaluation, _ = scaled_matrices(pair)
            self.assertEqual([a.shape[1] for a in evaluation], [2, 1, 8])

    def test_evaluation_data_cannot_change_training_scales_or_pca(self):
        for kind in ("signed", "envelope"):
            a = fixed_pair(self.evaluation, self.training, kind, 0, 1, 50, 25)
            b = fixed_pair(100 * self.evaluation + 30, self.training, kind, 0, 1, 50, 25)
            for name in ("mean", "loading", "scale"):
                np.testing.assert_array_equal(a["pca"][name], b["pca"][name])
            for left, right in zip(scaled_matrices(a)[1], scaled_matrices(b)[1]):
                np.testing.assert_array_equal(left, right)
        with self.assertRaisesRegex(ValueError, "Independent"):
            fixed_pair(self.training.copy(), self.training, "signed", 0, 1, 50, 25)

    def test_temporal_exclusion_failure_is_missing_not_zero(self):
        result = estimate(self.evaluation, self.training, "signed", 0, 1, 50, 526, 0)
        self.assertFalse(result["ksg_available"])
        self.assertIsNone(result["ksg"])
        self.assertIn("Insufficient eligible neighbors", result["ksg_reason"])
        self.assertTrue(result["linear_available"])

    def test_cross_representation_comparison_requires_joint_coverage(self):
        rows = []
        for seed in range(2):
            for kind in ("signed", "envelope"):
                for strength in (0., 16.):
                    value = strength / 10
                    if seed == 1 and kind == "envelope" and strength == 0:
                        value = None
                    rows.append(dict(case="hbo_injection", samples=1351, seed=seed,
                                     representation=kind, role="forward", strength=strength,
                                     ksg=value, linear=value))
        result = next(r for r in paired_comparison(rows) if r["metric"] == "ksg"
                      and r["role"] == "forward" and r["strength"] == 16)
        self.assertEqual(result["n_paired"], 1)
        self.assertAlmostEqual(result["signed_median_delta"], 1.6)

    def test_existing_native_envelope_control_reaches_estimator(self):
        changes = []
        for seed in range(3):
            stats = []
            for edge in (False, True):
                tr, _, _, meta = native_fixture(30000 + seed, 1351, edge)
                ev, _, _, _ = native_fixture(40000 + seed, 1351, edge)
                result = estimate(ev, tr, "native", 0, 1, meta["lag_samples"], 25, seed)
                self.assertTrue(result["ksg_available"], result["ksg_reason"])
                stats.append(result["ksg"])
            changes.append(stats[1] - stats[0])
        self.assertGreater(float(np.median(changes)), .05)


if __name__ == "__main__":
    unittest.main()
