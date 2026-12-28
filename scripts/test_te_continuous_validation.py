"""Endpoint, null-history, availability, and frozen-design regression checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from continuous_joint_te import estimator_inputs, pair_inputs
from diagnose_joint_envelope_te import ROOT, normalize
from summarize_continuous_joint_validation import audit_records, gate, summaries
from validate_continuous_joint_te import continuous_inference, freeze, task_specs


def example_pair():
    rng = np.random.default_rng(12981)
    amplitudes = normalize(np.exp(.3 * rng.normal(size=(5, 240))))
    training = normalize(np.exp(.3 * rng.normal(size=(5, 260))))
    def embed(row):
        return np.column_stack([row[3:], row[:-3]])
    prepared = {"amplitudes": amplitudes, "training_amplitudes": training,
                "vectors": [embed(row) for row in amplitudes],
                "training_vectors": [embed(row) for row in training],
                "tau": 3, "d": 2, "span": 3, "u_max": 12, "theiler": 25,
                "history_lags": np.full((5, 5), 5)}
    return pair_inputs(prepared, 0, 1)


class ContinuousValidationTests(unittest.TestCase):
    def test_scalar_and_embedded_rebuild_both_target_histories(self):
        pair = example_pair()
        self.assertEqual(pair["keep_target"], [0, 1])
        target = np.exp(np.random.default_rng(12982).normal(0, .3, 240))
        sx, sy, sz = estimator_inputs(pair, "full", scalar_future=True, target_envelope=target)
        ex, ey, ez = estimator_inputs(pair, "full", target_envelope=target)
        ox, oy, oz = estimator_inputs(pair, "full", scalar_future=True)
        np.testing.assert_array_equal(sx, ex)
        np.testing.assert_array_equal(sx, ox)
        np.testing.assert_array_equal(sy, ey[:, :1])
        np.testing.assert_array_equal(sz, ez)
        np.testing.assert_array_equal(sz[:, 2:], oz[:, 2:])
        self.assertFalse(np.array_equal(sy, oy))
        self.assertFalse(np.array_equal(sz[:, :2], oz[:, :2]))
        row = normalize(target)
        t = pair["times"]
        raw_now = row[t, None]
        expected = (raw_now - pair["yt"].mean(axis=0)[:1]) / pair["yt"].std(axis=0)[:1]
        np.testing.assert_allclose(sy, expected)
        raw_past = np.column_stack([row[t - 1], row[t - 4]])
        np.testing.assert_allclose(sz[:, :2], (raw_past - pair["ypt"].mean(axis=0)) / pair["ypt"].std(axis=0))

    def test_inference_uses_all_draws_fixed_times_and_atomic_availability(self):
        pair = example_pair()
        draws = np.random.default_rng(12983).normal(0, .3, (3, 240))
        bad = draws.copy()
        bad[1, 10] = np.nan
        from continuous_joint_te import ksg_cmi
        with patch("validate_continuous_joint_te.ksg_cmi", wraps=ksg_cmi) as estimate:
            result = continuous_inference(pair, "full", {"known": draws, "bad": bad},
                                          scalar_future=True, seed=37)
        self.assertTrue(result["available"])
        self.assertTrue(result["nulls"]["known"]["available"])
        self.assertEqual(len(result["nulls"]["known"]["distribution_nats"]), 3)
        self.assertIn(result["nulls"]["known"]["p_value"], (.25, .5, .75, 1.))
        self.assertFalse(result["nulls"]["bad"]["available"])
        self.assertNotIn("p_value", result["nulls"]["bad"])
        for call in estimate.call_args_list:
            np.testing.assert_array_equal(call.kwargs["times"], pair["times"])
            self.assertEqual(call.kwargs["theiler"], 25)
            self.assertEqual(call.args[1].shape[1], 1)

    def test_unavailable_observation_is_not_a_negative_test(self):
        pair = example_pair()
        pair["prepared"]["theiler"] = 1000
        result = continuous_inference(pair, "full", {"known": np.zeros((3, 240))},
                                      scalar_future=True, seed=37)
        self.assertFalse(result["available"])
        record = {"case": "native_variance_common", "seed": 12981, "n_samples": 1351,
                  "pairs": [{"source": 0, "target": 1,
                             "method3": {"known": {"available": False}},
                             "continuous": {"full": {"scalar_future": result}}}]}
        rows = summaries([record])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["total"], 1)
            self.assertEqual(row["available"], 0)
            self.assertEqual(row["null_gate"], "INVALID")
            self.assertIsNone(row["rate"])

    def test_wilson_gates_and_complete_record_coverage(self):
        self.assertEqual(gate(0, 100, 100), "PASS")
        self.assertEqual(gate(10, 20, 20), "FAIL")
        self.assertEqual(gate(0, 20, 20), "INCONCLUSIVE")
        self.assertEqual(gate(0, 100, 99), "INVALID")
        plan = {"tasks": [("one_edge", 12981, 1351)]}
        record = {"case": "one_edge", "seed": 12981, "n_samples": 1351,
                  "training_sha256": "a", "evaluation_sha256": "b",
                  "pairs": [{"source": 0, "target": 1}]}
        audit_records([record], plan)
        for records in ([], [record, record]):
            with self.assertRaises(ValueError):
                audit_records(records, plan)
        changed = copy.deepcopy(record)
        changed["training_sha256"] = "b"
        with self.assertRaises(ValueError):
            audit_records([changed], plan)

    def test_freeze_writes_provenance_before_sampling_and_rejects_reuse(self):
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with patch("validate_continuous_joint_te.fixture", side_effect=AssertionError("sampling before freeze")):
                plan = freeze(output, config, 1, True)
            self.assertTrue((output / "source_snapshot.tar.gz").exists())
            self.assertEqual(json.loads((output / "PROTOCOL.json").read_text())["tasks"],
                             [list(s) for s in task_specs(True)])
            self.assertEqual(plan["primary"], "scalar_future/full")
            with self.assertRaises(FileExistsError):
                freeze(output, config, 1, True)
        specs = task_specs()
        self.assertEqual(len(specs), 270)
        self.assertEqual(len(set(specs)), len(specs))
        self.assertTrue(all(seed >= 13000 for _, seed, _ in specs))


if __name__ == "__main__":
    unittest.main()
