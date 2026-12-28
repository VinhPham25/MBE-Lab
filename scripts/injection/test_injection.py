"""Tests for the injection harness: exact injection algebra and equivalence with the real-data runner."""
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from diagnose_joint_envelope_te import ROOT
from evaluate_envelope_refinement import get_p4, prepare_fixture
from injection.injection_core import (DEFAULT_ARMS, inject_lagged_copy, injected_variance_fraction,
                                      run_window_pairs)
from injection.run_injection_te import unit_path

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())


class InjectionAlgebraTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.data = np.cumsum(rng.normal(size=(5, 3000)), axis=1) * np.array([[1], [2], [3], [4], [5]]) + 7

    def test_zero_strength_is_identity_copy(self):
        out = inject_lagged_copy(self.data, 0, 2, 0.0, 50)
        np.testing.assert_array_equal(out, self.data)
        self.assertIsNot(out, self.data)

    def test_only_target_row_changes_and_component_is_delayed_scaled_source(self):
        out = inject_lagged_copy(self.data, 1, 3, 2.0, 50)
        for row in (0, 1, 2, 4):
            np.testing.assert_array_equal(out[row], self.data[row])
        comp = out[3] - self.data[3]
        x = self.data[1] - self.data[1].mean()
        np.testing.assert_allclose(comp[50:], 2.0 * self.data[3].std() / x.std() * x[:-50])
        np.testing.assert_allclose(comp[:50], comp[50] * 0 + comp[0])  # leading samples repeat the first value

    def test_strength_is_std_ratio_of_injected_component(self):
        for strength in (0.5, 1.0, 4.0):
            out = inject_lagged_copy(self.data, 0, 4, strength, 25)
            comp = (out[4] - self.data[4])[25:]
            self.assertAlmostEqual(comp.std() / self.data[4].std(), strength, delta=0.02 * strength)

    def test_variance_fraction_matches_direct_computation(self):
        out = inject_lagged_copy(self.data, 2, 0, 1.0, 50)
        frac = injected_variance_fraction(self.data, 2, 0, 1.0, 50)
        self.assertAlmostEqual(frac, float(np.var(out[0] - self.data[0]) / np.var(out[0])))

    def test_invalid_arguments_raise(self):
        for args in ((self.data, 0, 0, 1.0, 50), (self.data, 0, 9, 1.0, 50), (self.data, 0, 1, -1.0, 50),
                     (self.data, 0, 1, 1.0, 0), (self.data, 0, 1, 1.0, 3000)):
            with self.assertRaises(ValueError):
                inject_lagged_copy(*args)
        flat = self.data.copy()
        flat[1] = 3.0
        with self.assertRaises(ValueError):
            inject_lagged_copy(flat, 1, 2, 1.0, 10)

    def test_unit_path_names_are_unique(self):
        a = unit_path("o", "A1", "real", (0, 2), 0.5)
        b = unit_path("o", "A1", "real", (0, 2), 1.0)
        c = unit_path("o", "A1", "real", None, 0.0)
        self.assertEqual(len({a, b, c}), 3)
        self.assertTrue(c.name.endswith("baseline.csv"))


class RunnerEquivalenceTests(unittest.TestCase):
    """The subset runner must reproduce `run_real_data_te.run_window` for the same pair and seed."""

    def test_matches_existing_run_window(self):
        from real_data_te.run_real_data_te import PAIRS, run_window
        data, train = prepare_fixture("one_edge", 12201, CONFIG)[:2]
        p4 = get_p4()
        valid = [0, 1, 2, 3, 4]
        full, _ = run_window(data, train, CONFIG, p4, 3, "T1", 1, 1, valid, methods=tuple(DEFAULT_ARMS))
        sub = run_window_pairs(data, train, CONFIG, p4, 3, "T1", 1, 1, valid, [(0, 1), (3, 2)], DEFAULT_ARMS)
        for pair in ((0, 1), (3, 2)):
            for arm in DEFAULT_ARMS:
                for key in ("connectivity", "ete_connectivity", "null_mean", "p_value"):
                    np.testing.assert_allclose(sub[pair][arm][key], full[arm][PAIRS.index(pair)][key],
                                               rtol=0, atol=1e-12, equal_nan=True, err_msg=f"{pair} {arm} {key}")

    def test_missing_roi_gives_nan_with_reason(self):
        data, train = prepare_fixture("one_edge", 12201, CONFIG)[:2]
        res = run_window_pairs(data[:3], train[:3], CONFIG, get_p4(), 3, "T1", 1, 1, [0, 1, 2], [(0, 4)],
                               ("ng_free",))
        self.assertTrue(np.isnan(res[(0, 4)]["ng_free"]["p_value"]))
        self.assertEqual(res[(0, 4)]["_why"]["ng_free"], "roi_not_available_for_subject")


if __name__ == "__main__":
    unittest.main()
