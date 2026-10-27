"""Focused regression proof: .venv/bin/python scripts/test_te_pipeline_fixes.py."""
import copy
import json
import logging
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from validate_te_toy import ROOT, TE, load_module, pca_sign_probe
from validate_te_baseline import analytic_checks, entropy_reference

logging.disable(logging.CRITICAL)
p4 = load_module("regression_p4", TE / "phase_4/14_amplitude_dste.py")
multi = p4._get_multivariate()
core = p4._get_core()
ete = load_module("regression_ete", TE / "11_symbolic_ete_core.py")
pipeline = load_module("regression_pipeline", TE / "phase_1/02_bivariate_dspte_pipeline.py")
from conditional_te import lag_profiles


class ConditionalTEFixes(unittest.TestCase):
    def config(self):
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
        cfg["stage_e_transfer_entropy"]["phase_4"]["history_alignment"] = {"enabled": False}
        cfg["stage_e_transfer_entropy"]["phase_4"]["ete"]["surrogate_method"] = "circular_shift"
        cfg["stage_e_transfer_entropy"]["phase_4"]["ete"]["n_surrogates"] = 9
        return cfg

    def test_known_population_and_independent_entropy_answers(self):
        checks = analytic_checks(core, multi)
        self.assertEqual(len(checks), 24)
        self.assertTrue(all(c["pass"] for c in checks))

    def test_batched_multilag_counts_match_independent_entropy(self):
        rng = np.random.default_rng(32)
        source, target, z1, z2 = rng.integers(0, 3, (4, 3000))
        shifted = np.roll(source, 17)
        actual = lag_profiles(np.array([source, shifted]), target, [z1, z2], 3, range(1, 6))
        for row, x in enumerate([source, shifted]):
            for lag in range(1, 6):
                crop = 5 - lag
                expected = entropy_reference(x[crop:], target[crop:], [z1[crop:], z2[crop:]], lag)
                self.assertAlmostEqual(actual[row, lag - 1], expected, places=12)

    def test_pca_quantizer_is_sign_invariant(self):
        result = pca_sign_probe(multi)
        self.assertTrue(result["partitions_equivalent_up_to_relabeling"])

    def test_two_components_remain_two_conditioners(self):
        rng = np.random.default_rng(15)
        embeddings = [rng.normal(size=(2000, 2)) for _ in range(3)]
        x, y = rng.integers(0, 3, (2, 2000))
        raw, delay, profile, meta = multi.compute_conditional_dspte_multidelay(
            x, y, [x, y, x], 3, u_max=8, pca_compress=True,
            embedded_z_list=embeddings, codebook=rng.normal(size=(3, 2)), pca_n_components=2)
        self.assertTrue(np.isfinite(raw))
        self.assertEqual(meta["table_shape"], (3,) * 5)
        self.assertEqual(len(meta["conditioner_symbols"]), 2)
        direct, _ = multi.compute_conditional_dspte_at_lag(
            x[8-delay:], y[8-delay:], [z[8-delay:] for z in meta["conditioner_symbols"]], delay, 3)
        self.assertAlmostEqual(raw, direct, places=12)

    def test_unsupported_tables_never_drop_conditioning(self):
        rng = np.random.default_rng(8)
        x, y, z1, z2 = rng.integers(0, 4, (4, 1351))
        value, meta = multi.compute_conditional_dspte_at_lag(x, y, [z1, z2], 1, 4)
        self.assertTrue(np.isnan(value))
        self.assertFalse(meta["fallback"])
        self.assertEqual(meta["invalid_reason"], "insufficient_joint_table_samples")

    def test_null_repeats_full_search_and_uses_plus_one(self):
        rng = np.random.default_rng(42)
        x = rng.integers(0, 2, 2000)
        y = np.roll(x, 3)
        result = ete.compute_pair_ete(x, y, [], 1, 2, {"n_surrogates": 39}, seed=7, u_max=8)
        self.assertEqual(result["optimal_delay"], 3)
        self.assertEqual(result["searched_lags"], list(range(1, 9)))
        self.assertGreaterEqual(result["min_shift"], 8 + round(.05 * len(x)))
        shifts = np.random.default_rng(7).integers(result["min_shift"], len(x)-result["min_shift"]+1, 39)
        reference = []
        for shift in shifts:
            shifted = np.roll(x, shift)
            reference.append(max(entropy_reference(shifted[8-lag:], y[8-lag:], [], lag)
                                 for lag in range(1, 9)))
        np.testing.assert_allclose(result["null_distribution"], reference, atol=1e-12)
        self.assertEqual(result["p_value"], 1 / 40)
        self.assertLess(result["p_value"], .05)

    def test_missing_roi_masks_and_canonical_vector(self):
        cfg = self.config()
        x = np.random.default_rng(17).normal(size=(5, 1351))
        x[4] = np.nan
        matrices, meta = ete.compute_symbolic_ete_matrix(
            p4.compute_amplitude_conditional_dste_matrix, x, cfg,
            ["LPFC", "CPFC", "RPFC", "LM1", "SMA"])
        for key in ["raw", "ete", "p_value", "delay"]:
            self.assertTrue(np.isnan(matrices[key][4, :4]).all())
            self.assertTrue(np.isnan(matrices[key][:4, 4]).all())
        self.assertFalse(matrices["valid_roi_mask"][4])
        self.assertFalse(matrices["valid_edge_mask"][4].any())
        names = ["LPFC", "CPFC", "RPFC", "LM1"]
        vec = pipeline.extract_connectivity_vector(matrices["ete"][:4, :4], names)
        self.assertEqual(np.isnan(vec).sum(), 8)
        for pair in meta["raw_metadata"]["pair_diagnostics"].values():
            self.assertNotIn("SMA", pair["conditioner_roi_names"])

    def test_too_short_and_partially_missing_inputs_are_rejected(self):
        cfg = self.config()
        with self.assertRaises(ValueError):
            p4.compute_amplitude_conditional_dste_matrix(np.ones((5, 3)), cfg)
        x = np.ones((5, 1351))
        x[0, 10] = np.nan
        with self.assertRaises(ValueError):
            p4.compute_amplitude_conditional_dste_matrix(x, cfg)

    def test_invalid_symbols_are_rejected(self):
        for bad in [np.array([0., np.nan]), np.array([0., .5]), np.array([0, 4])]:
            with self.assertRaises(ValueError):
                multi.compute_conditional_dspte_at_lag(bad, np.zeros(2), [], 1, 4)

    def test_window_ete_uses_exact_stored_conditioners(self):
        cfg = self.config()
        cfg["stage_e_transfer_entropy"]["phase_4"]["k0_max"] = 3
        cfg["stage_e_transfer_entropy"]["phase_4"]["conditional_pca"]["n_components"] = 2
        x = np.random.default_rng(9).normal(size=(5, 1351))
        matrices, meta = ete.compute_symbolic_ete_matrix(p4.compute_amplitude_conditional_dste_matrix, x, cfg)
        stored = meta["raw_metadata"]["conditioner_symbols_per_pair"]
        self.assertTrue(all(len(z) == 2 for z in stored.values()))
        self.assertTrue(np.isfinite(matrices["p_value"][~np.eye(5, dtype=bool)]).all())
        for pair in meta["pair_meta"].values():
            self.assertAlmostEqual(pair["raw_te"], pair["raw_te_original_pipeline"], places=12)

    def test_all_missing_window_is_unavailable(self):
        matrices, meta = ete.compute_symbolic_ete_matrix(
            p4.compute_amplitude_conditional_dste_matrix,
            np.full((5, 1351), np.nan), self.config())
        self.assertFalse(matrices["valid_edge_mask"].any())
        self.assertFalse(matrices["valid_roi_mask"].any())
        self.assertTrue(np.isnan(matrices["ete"][~np.eye(5, dtype=bool)]).all())

    def test_phase_two_preserves_missing_regions(self):
        x = np.random.default_rng(15).uniform(-np.pi, np.pi, (5, 1351))
        x[4] = np.nan
        matrix, delays, meta = multi.compute_multivariate_dspte_matrix(
            x, [1] * 5, self.config(), ["LPFC", "CPFC", "RPFC", "LM1", "SMA"])
        self.assertTrue(np.isnan(matrix[4, :4]).all())
        self.assertTrue(np.isnan(delays[4, :4]).all())
        self.assertTrue(np.isfinite(matrix[:4, :4]).all())

    def test_insufficient_shift_range_is_unavailable(self):
        x, y = np.random.default_rng(18).integers(0, 2, (2, 200))
        result = ete.compute_pair_ete(x, y, [], 1, 2, {"n_surrogates": 9}, u_max=90)
        self.assertFalse(result["valid"])
        self.assertEqual(result["invalid_reason"], "insufficient_source_shift_range")
        self.assertTrue(np.isnan(result["p_value"]))

    def test_saved_validity_and_conditioning_survive_reload(self):
        module = load_module("regression_ete_io", TE / "phase_4/19_amplitude_ete.py")
        cfg = self.config()
        vec = np.arange(20, dtype=float)
        vec[0] = np.nan
        win = {key: vec.copy() for key in ["connectivity", "ete_connectivity", "null_mean",
               "null_std", "p_value", "z_score", "delays"]}
        win["conditioning_metadata"] = {"pairs": {"0,1": {"conditioner_roi_names": ["RPFC", "LM1", "SMA"]}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subject.npz"
            module._save_subject_amplitude_ete_npz("R1", {"Tr_1": {"Win_1": win}},
                ["LPFC", "CPFC", "RPFC", "LM1", "SMA"], path, {}, cfg)
            saved = np.load(path)
            self.assertFalse(saved["Tr_1_valid_edge_mask"][0, 0])
            loaded = module._load_subject_amplitude_ete_npz(path, config=cfg)["Tr_1"]["Win_1"]
            self.assertTrue(np.isnan(loaded["ete_connectivity"][0]))
            self.assertEqual(loaded["conditioning_metadata"], win["conditioning_metadata"])
            changed = copy.deepcopy(cfg)
            changed["stage_e_transfer_entropy"]["signal"]["u_max"] += 1
            self.assertIsNone(module._load_subject_amplitude_ete_npz(path, config=changed))
            np.savez(path, trial_ids=np.array(["Tr_1"]))
            self.assertIsNone(module._load_subject_amplitude_ete_npz(path))

    def test_group_counts_exclude_unavailable_connections(self):
        module = load_module("regression_groups", TE / "phase_4/15_amplitude_dste_group.py")
        cfg = self.config()
        cfg["stage_e_transfer_entropy"]["subjects"] = {"Expert": ["R1"], "Novice": ["R2"]}
        values = np.ones((20, 2))
        values[0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            module._p4_group_dir = lambda config: Path(directory)
            module._p4_conn_dir = lambda config: Path(directory)
            module._connection_labels = lambda: list(range(20))
            module._load_subject_npz_lists = lambda *args: ([{"Tr_1_connectivity": values}], [{"Tr_1_connectivity": values}])
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                expert, novice = module.build_p4_group_arrays_subject_mean(config=cfg, overwrite=True)
            self.assertTrue(np.isnan(expert[0, 0, 0]))
            counts = np.load(Path(directory) / "B_Exp_amplitude_mean.npz")["valid_subject_counts"]
            self.assertEqual(counts[0, 0], 0)
            self.assertEqual(counts[1, 0], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
