"""Full-run harness checks, independent of candidate acceptance outcomes."""
import unittest
import yaml

from diagnose_joint_envelope_te import ROOT
from evaluate_nonlinear_mean_te import CASE_COUNTS, evaluate_fixture, gate


class FullMeanRunnerTests(unittest.TestCase):
    def test_protocol_counts_and_null_gate(self):
        self.assertEqual(sum(CASE_COUNTS.values()), 2860)
        self.assertEqual(gate(0, 300, 0)[1], "PASS")
        self.assertEqual(gate(8, 300, 0)[1], "INCONCLUSIVE")
        self.assertEqual(gate(30, 300, 0)[1], "FAIL")
        self.assertEqual(gate(0, 300, 1)[1], "INVALID")

    def test_all_network_edges_preserve_the_observed_statistic(self):
        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        config["stage_e_transfer_entropy"]["phase_4"]["ete"]["n_surrogates"] = 19
        record = evaluate_fixture(("one_edge", 10001, config))
        self.assertEqual(len(record["pairs"]), 40)
        self.assertEqual(len(record["networks"]), 2)
        self.assertTrue(all(row["available"] for row in record["pairs"]))
        pairs = {(r["model"], r["source"], r["target"]): r for r in record["pairs"]}
        for src in range(5):
            for tgt in range(5):
                if src != tgt:
                    self.assertEqual(pairs["baseline", src, tgt]["raw_te_nats"], pairs["mean_only", src, tgt]["raw_te_nats"])


if __name__ == "__main__":
    unittest.main()
