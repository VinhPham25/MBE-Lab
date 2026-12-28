from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from task_progress.normalization import average_trial, matched_seconds, strict_trial_mean
from task_progress.methods import METHODS, settings_for
from task_progress.run_study import immutable_json, prepare_sim, seal_inputs, subject_job, validate_inputs, write_inputs
from task_progress.statistics import bh_five, classification_job, paired_features


class AveragingTests(unittest.TestCase):
    def test_integer_blocks_and_all_roi_alignment(self):
        x = np.arange(18.).reshape(2, 9)
        pooled, meta = average_trial(x, 3)
        np.testing.assert_array_equal(pooled, x.reshape(2, 3, 3).mean(axis=2))
        np.testing.assert_array_equal(meta["sample_boundaries"], [0, 3, 6, 9])

    def test_fractional_boundaries_preserve_all_samples(self):
        x = np.array([[0., 1., 2., 3., 4.]])
        pooled, _ = average_trial(x, 2)
        np.testing.assert_allclose(pooled, [[.8, 3.2]])
        np.testing.assert_allclose(pooled.mean(), x.mean())

    def test_original_mean_and_constant_rows_across_real_lengths(self):
        rng = np.random.default_rng(42)
        for length in (1426, 2901, 8576):
            x = rng.normal(size=(4, length))
            x[0] = 7
            before = x.copy()
            y, meta = average_trial(x)
            self.assertEqual(y.shape, (4, 450))
            np.testing.assert_allclose(y.mean(axis=1), x.mean(axis=1), atol=1e-12)
            np.testing.assert_allclose(y[0], 7, atol=1e-10)
            np.testing.assert_array_equal(x, before)
            self.assertEqual(meta["original_duration_s"], (length - 1) / 25)

    def test_repeat_stretch_equivalence(self):
        x = np.arange(1350.).reshape(1, -1)
        np.testing.assert_allclose(average_trial(x)[0], average_trial(np.repeat(x, 2, axis=1))[0])

    def test_missing_rows_remain_missing_partial_or_infinite_rejected(self):
        x = np.ones((3, 900))
        x[1] = np.nan
        y, _ = average_trial(x)
        self.assertTrue(np.isnan(y[1]).all())
        for bad in (np.nan, np.inf):
            x[0, 3] = bad
            with self.assertRaises(ValueError):
                average_trial(x)

    def test_no_upsampling_or_invalid_rate(self):
        for points, fs in ((901, 25), (450.5, 25), (True, 25), (450, 0)):
            with self.assertRaises(ValueError):
                average_trial(np.ones((2, 900)), points, sfreq=fs)

    def test_control_inclusive_endpoint_and_strict_two_trial_contribution(self):
        x = np.arange(3000.).reshape(1, -1)
        np.testing.assert_array_equal(matched_seconds(x), x[:, :1351])
        y = strict_trial_mean([[1, np.nan, 3], [3, 2, np.nan]])
        np.testing.assert_allclose(y, [2, np.nan, np.nan], equal_nan=True)
        with self.assertRaises(ValueError):
            strict_trial_mean([[1, 2]])


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "config.yaml").read_text())

    def test_temporal_conversion_does_not_mutate_production_settings(self):
        old = copy.deepcopy(self.cfg)
        cfg, spec = settings_for(self.cfg, "normalized")
        self.assertEqual(self.cfg, old)
        self.assertEqual((spec["gc_order"], spec["u_max"], spec["history_ar_max_order"]), (7, 100, 3))
        self.assertEqual(spec["temporal_exclusion_min_samples"], 8)
        self.assertEqual(spec["cp_lag_step_max"], 17)
        self.assertEqual(spec["sample_rate"], 450)
        np.testing.assert_allclose(spec["gc_band"], [.54, 3.78])
        self.assertEqual(cfg["stage_e_transfer_entropy"]["signal"]["embedding_dimension"], 2)
        _, control = settings_for(self.cfg, "matched_seconds")
        self.assertEqual((control["gc_order"], control["u_max"], control["sample_rate"]), (20, 300, 25))

    def test_input_provenance_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "protocol.json"
            immutable_json(p, dict(x=[1, 2]))
            immutable_json(p, dict(x=[1, 2]))
            with self.assertRaises(ValueError):
                immutable_json(p, dict(x=[1, 3]))

    def test_incomplete_preparation_cannot_be_analyzed_as_a_complete_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "preparation is incomplete"):
                validate_inputs(root, "simulated")
            with self.assertRaisesRegex(ValueError, "expected 26"):
                seal_inputs(root, "simulated", 26)
            p = root / "simulated/inputs/cohort/sub/input.json"
            immutable_json(p, dict(subject="sub"))
            seal_inputs(root, "simulated", 1)
            self.assertEqual(validate_inputs(root, "simulated"), [p])
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError, "checksums changed"):
                validate_inputs(root, "simulated")

    def test_subject_runner_uses_disjoint_whole_trials_before_envelope(self):
        rng = np.random.default_rng(1)
        trials = [rng.normal(size=(3, 1426)), rng.normal(size=(3, 3001))]
        calls = []

        def estimate(ev, tr, names, cfg, arm, **kwargs):
            calls.append((ev.copy(), tr.copy(), arm))
            self.assertFalse(np.shares_memory(ev, tr))
            return {m: np.arange(20.) for m in METHODS}, {m: [""] * 20 for m in METHODS}, {}

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            meta = dict(cohort="real", subject="test", group="Expert", roi_names=["LPFC", "CPFC", "RPFC"])
            write_inputs(directory, meta, trials)
            with patch("task_progress.run_study.estimate_trial", estimate):
                subject_job(directory / "input.json", directory / "features.json", self.cfg, METHODS)
            np.testing.assert_allclose(calls[0][0], average_trial(trials[0])[0])
            np.testing.assert_allclose(calls[0][1], average_trial(trials[1])[0])
            np.testing.assert_array_equal(calls[1][0], calls[0][1])
            np.testing.assert_array_equal(calls[2][0], trials[0][:, :1351])
            self.assertEqual(len(calls), 4)
            result = json.loads((directory / "features.json").read_text())
            self.assertEqual(result["arms"]["normalized"]["subject_values"]["gc"], list(np.arange(20.)))

    def test_pairing_prevents_imputed_entire_subject_and_unmatched_edges(self):
        subjects = []
        for a, b in (([1, None], [2, 3]), ([None, None], [2, 3])):
            subjects.append(dict(arms={arm: dict(subject_values={"gc": v})
                                      for arm, v in (("normalized", a), ("matched_seconds", b))}))
        X, keep, _ = paired_features(subjects, "gc")
        np.testing.assert_array_equal(keep, [True, False])
        self.assertTrue(np.isnan(X["matched_seconds"][0, 1]))

    def test_bh_uses_predeclared_five_method_family(self):
        rows = [dict(p_auc=.01), dict(p_auc=.04), dict(p_auc=None), dict(p_auc=.5), dict(p_auc=.9)]
        bh_five(rows)
        self.assertAlmostEqual(rows[0]["q_five_methods"], .05)
        self.assertAlmostEqual(rows[1]["q_five_methods"], .1)
        self.assertIsNone(rows[2]["q_five_methods"])

    def test_simulation_duration_conditions_share_exact_recording_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("builtins.print"):
                prepare_sim(root, range(1), [0], ["realistic"], False)
            self.assertEqual(len(validate_inputs(root, "simulated")), 26)
            prefix = root / "simulated/inputs"
            with np.load(prefix / "S1_00_realistic_effect0_unequal/E001/signals.npz") as longer, np.load(prefix / "S1_00_realistic_effect0_equal/E001/signals.npz") as equal:
                for trial in (1, 2):
                    np.testing.assert_array_equal(longer[f"Tr_{trial}_original"][:, :1351], equal[f"Tr_{trial}_original"])
                    np.testing.assert_array_equal(longer[f"Tr_{trial}_matched_seconds"], equal[f"Tr_{trial}_matched_seconds"])
                    self.assertEqual(longer[f"Tr_{trial}_normalized"].shape, (5, 450))
                self.assertFalse(np.array_equal(longer["Tr_1_original"], longer["Tr_2_original"]))

    def test_actual_classifier_refits_exact_balanced_permutations(self):
        subjects = []
        for i in range(6):
            y = int(i < 3)
            values = [float(10 * y + i / 10)] * 20
            subjects.append(dict(metadata=dict(subject=str(i), group="Expert" if y else "Novice",
                                               original_trial_samples=[1501 + i, 1501 + i]),
                                 arms={arm: dict(subject_values={"gc": values}) for arm in ("normalized", "matched_seconds")}))
        rows = classification_job(subjects, "test", "gc", 2, True)
        for row in rows:
            self.assertEqual(row["n_subjects"], 6)
            self.assertEqual(row["n_perm"], 19)
            self.assertTrue(row["exact_permutations"])
            self.assertEqual(row["auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
