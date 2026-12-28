"""Scientific invariants for HRF-like horizon and representation comparisons."""
import unittest
from dataclasses import replace

import numpy as np

from injection.run_history_calibration import matrices
from injection.run_timescale_comparison import bootstrap_auc, calibration_case, cohort_design, subject_profiles
from injection.timescale_controls import (
    COUPLINGS, FS, GAPS, LAG, N, PAIRS, leakage_audit, make_pair, oracle_target,
    paired_recordings, recording, representation, subject_spec,
)


class TimescaleTests(unittest.TestCase):
    def test_neural_edge_is_controlled_without_changing_source_or_nuisance(self):
        spec = subject_spec(990001)
        baseline = recording(990001, 0, 0., spec)
        coupled = recording(990001, 0, .35, spec, (baseline.gains, baseline.offsets))
        np.testing.assert_array_equal(baseline.neural[[0, 2, 3, 4]], coupled.neural[[0, 2, 3, 4]])
        np.testing.assert_array_equal(baseline.nuisance, coupled.nuisance)
        np.testing.assert_array_equal(baseline.measurement, coupled.measurement)
        np.testing.assert_array_equal(baseline.processed[[0, 2, 3, 4]], coupled.processed[[0, 2, 3, 4]])
        difference = coupled.neural[1] - baseline.neural[1]
        expected = .5 * difference[LAG - 1:-1] + .35 * coupled.neural[0, :-LAG]
        np.testing.assert_allclose(difference[LAG:], expected, atol=1e-12)

    def test_training_gains_and_offsets_are_frozen_on_evaluation(self):
        tr, ev, _, _ = paired_recordings(990002, .35)
        np.testing.assert_array_equal(tr.gains, ev.gains)
        np.testing.assert_array_equal(tr.offsets, ev.offsets)
        self.assertFalse(np.array_equal(tr.window, ev.window))
        self.assertGreater(np.ptp(subject_spec(990002)["hrf_shifts"]), .1)

    def test_oracle_preserves_shared_paths_and_removes_direct_source(self):
        _, ev, _, _ = paired_recordings(990003, .35)
        before = ev.processed.copy()
        a = oracle_target(ev, np.random.default_rng(73))
        changed_source = ev.neural.copy()
        changed_source[0] *= 100
        b = oracle_target(replace(ev, neural=changed_source), np.random.default_rng(73))
        np.testing.assert_array_equal(a, b)
        c = oracle_target(replace(ev, common=ev.common + 1.), np.random.default_rng(73))
        self.assertGreater(float(np.max(np.abs(c - a))), .1)
        np.testing.assert_array_equal(ev.processed, before)

    def test_horizons_use_identical_physical_rows_and_no_later_nominal_inputs(self):
        tr, ev, _, _ = paired_recordings(990004, .35)
        for kind in ("signed", "envelope"):
            represented = representation(ev.window, kind)
            for gap in GAPS:
                pair = make_pair(ev.window, tr.window, kind, gap)
                times = pair["times"]
                np.testing.assert_array_equal(times, np.arange(325, N))
                np.testing.assert_array_equal(pair["x"][:, 0], represented[0, times - LAG])
                np.testing.assert_array_equal(pair["yp"][:, 0], represented[1, times - gap])
                np.testing.assert_array_equal(pair["z"][:, 0], represented[2, times - gap])
                self.assertLessEqual(gap, LAG)
                self.assertEqual(sum(a.shape[1] for a in matrices(pair)[0]), 11)
        self.assertEqual(12 / FS, .48)

    def test_future_perturbation_distinguishes_causal_filter_and_full_window_transforms(self):
        rows = leakage_audit()
        causal_signed = [r for r in rows if r["filter"] == "causal" and r["representation"] == "signed"]
        self.assertTrue(all(r["maximum_past_change"] == 0 for r in causal_signed))
        for filt, kind in (("offline_zero_phase", "signed"), ("causal", "envelope")):
            selected = [r for r in rows if r["filter"] == filt and r["representation"] == kind]
            self.assertTrue(all(r["maximum_past_change"] > 1e-6 for r in selected))

    def test_classifier_train_and_test_subjects_are_disjoint_and_balanced(self):
        design = cohort_design(80)
        for partition in ("train", "test"):
            selected = [s for s in design if s["partition"] == partition]
            self.assertEqual(len(selected), 40)
            self.assertEqual(sum(s["group"] for s in selected), 20)
        self.assertEqual(len({s["subject"] for s in design}), 80)

    def test_common_trial_aggregation_recovers_two_trials_without_filling_nan(self):
        design = [dict(subject=1, group=0, partition="train")]
        rows = []
        for trial in range(3):
            for source, target in PAIRS:
                for gap in GAPS:
                    for kind in ("signed", "envelope"):
                        rows.append(dict(subject=1, coupling=0., trial=trial, source=source, target=target,
                                         gap_samples=gap, representation=kind, ksg=float(trial + 1)))
        rows[0]["ksg"] = None
        profiles, coverage = subject_profiles(rows, design, 3)
        self.assertEqual(coverage[0]["common_valid_trials"], 2)
        self.assertTrue(coverage[0]["included"])
        self.assertEqual(len(profiles), 10)
        self.assertTrue(all(p["forward"] == 2.5 and p["reverse"] == 2.5 for p in profiles))

    def test_paired_auc_bootstrap_uses_subjects_and_correct_tie_convention(self):
        labels = np.array([0, 0, 1, 1])
        negative = np.array([[0, 1], [1, 0]])
        positive = np.array([[2, 3], [3, 2]])
        np.testing.assert_array_equal(bootstrap_auc(labels, np.array([0., 0., 1., 1.]), (negative, positive)), [1., 1.])
        np.testing.assert_array_equal(bootstrap_auc(labels, np.zeros(4), (negative, positive)), [.5, .5])

    def test_end_to_end_calibration_preserves_unavailable_reasons_and_exact_grid(self):
        rows = calibration_case(990005, 0., 1)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["gap_samples"] for r in rows if r["null_method"] == "oracle_neural"}, set(GAPS))
        self.assertEqual({r["gap_samples"] for r in rows if r["null_method"] == "fitted_ar2_full_remove"}, {25})
        for row in rows:
            if row["p_value"] is None:
                self.assertTrue(row["unavailable_reason"])
            else:
                self.assertIn(row["p_value"], (.5, 1.))


if __name__ == "__main__":
    unittest.main()
