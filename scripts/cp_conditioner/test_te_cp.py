"""Tests for the CP conditioner arm: recovery, no leakage, surrogate invariance, NaN reasons, lags."""
import copy
import unittest

import numpy as np
import yaml

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import estimator_inputs, pair_inputs, prepare_continuous
from cp_conditioner.cp_continuous_te import (COMPRESSORS, CPCompressor, conditioner_tensor, cp_estimator_inputs,
                              cp_pair_inference, cp_settings, fit_pair_state, lag_grid, lag_step)
from cp_conditioner.cp_decomposition import CPError, cp_als, project_scores, reconstruct
from diagnose_joint_envelope_te import ROOT
from evaluate_envelope_refinement import get_p4, prepare_fixture
from cp_conditioner.ksg_arms import KSG_ARMS, ksg_arm_inference

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
SETTINGS = cp_settings(CONFIG)


def build(case="one_edge", seed=12201):
    data, train = prepare_fixture(case, seed, CONFIG)[:2]
    return prepare_continuous(data, train, CONFIG, get_p4())


class CPDecompositionTests(unittest.TestCase):
    def test_recovers_exact_low_rank_tensor_and_projection_matches(self):
        rng = np.random.default_rng(1)
        factors = [rng.normal(size=(n, 2)) for n in (3, 2, 3)]
        time_factor = rng.normal(size=(300, 2))
        tensor = reconstruct(time_factor, factors, (300, 3, 2, 3))
        fit = cp_als(tensor, 2, seed=2, ridge=1e-10, tol=1e-12)
        self.assertGreater(fit["fit"], 1 - 1e-6)
        np.testing.assert_allclose(project_scores(tensor, fit["factors"], ridge=1e-12),
                                   fit["time_factor"], atol=1e-5)
        for f in fit["factors"]:
            np.testing.assert_allclose(np.linalg.norm(f, axis=0), 1.0)

    def test_failures_have_typed_reasons(self):
        rng = np.random.default_rng(2)
        cases = [(np.zeros((50, 3, 2)), 1, "zero_tensor"),
                 (rng.normal(size=(50, 3, 2)), 7, "rank_exceeds_data"),
                 (np.where(np.eye(50)[:, :1] > 2, 1, np.nan) * np.ones((50, 3)), 1, "invalid_tensor"),
                 (rng.normal(size=(50, 3, 2)), 0, "invalid_rank")]
        for tensor, rank, reason in cases:
            with self.assertRaises(CPError) as ctx:
                cp_als(tensor, rank)
            self.assertEqual(ctx.exception.reason, reason)

    def test_ill_conditioned_projection_is_refused(self):
        factors = [np.ones((3, 2)), np.ones((2, 2))]
        with self.assertRaises(CPError) as ctx:
            project_scores(np.ones((10, 3, 2)), factors)
        self.assertEqual(ctx.exception.reason, "ill_conditioned_projection")


class CPPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = build()
        cls.lags = cls.prepared["history_lags"]
        cls.pair = pair_inputs(cls.prepared, 0, 1)

    def test_lag_grid_contains_selected_lag_stays_in_range_and_tiles(self):
        for center in (1, 5, 8, 9, 150, 292, 293, 300):
            grid = lag_grid(center, 8, 3, 300)
            self.assertIn(center, grid)
            self.assertTrue(grid.min() >= 1 and grid.max() <= 300)
            np.testing.assert_array_equal(np.diff(grid), [8, 8])
        np.testing.assert_array_equal(lag_grid(150, 8, 3, 300), [142, 150, 158])  # centred when room
        np.testing.assert_array_equal(lag_grid(3, 8, 3, 300), [3, 11, 19])        # slides forward
        np.testing.assert_array_equal(lag_grid(299, 8, 3, 300), [283, 291, 299])  # slides backward
        with self.assertRaises(CPError) as ctx:
            lag_grid(10, 200, 3, 300)
        self.assertEqual(ctx.exception.reason, "lag_range_too_small")

    def test_step_is_d_tau_capped(self):
        p = dict(d=2, tau=4)
        self.assertEqual(lag_step(p, SETTINGS), 8)
        self.assertEqual(lag_step(dict(d=2, tau=80), SETTINGS), SETTINGS["lag_step_max"])

    def test_tensor_shape_and_values_follow_selected_lags(self):
        p, lags = self.prepared, self.lags
        tensor = conditioner_tensor(p["vectors"], p, 0, 1, lags, SETTINGS)
        self.assertEqual(tensor.shape, (len(self.pair["t"]), 3, p["d"], SETTINGS["n_lags"]))
        step = lag_step(p, SETTINGS)
        grid = lag_grid(int(lags[2, 1]), step, SETTINGS["n_lags"], p["u_max"])
        expected = p["vectors"][2][self.pair["t"] - grid[1]]  # ROI 2 is first conditioner of pair (0,1)
        np.testing.assert_array_equal(tensor[:, 0, :, 1], expected)

    def test_factors_use_training_window_only(self):
        compressor = CPCompressor(2, SETTINGS)
        base = fit_pair_state(self.prepared, self.pair, self.lags, compressor)
        changed = copy.deepcopy(self.prepared)
        for v in changed["vectors"]:
            v *= 7.0
            v += 3.0
        second = fit_pair_state(changed, self.pair, self.lags, compressor)
        for a, b in zip(base["factors"], second["factors"]):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(base["mean"], second["mean"])
        np.testing.assert_array_equal(base["sd"], second["sd"])
        np.testing.assert_array_equal(base["score_sd"], second["score_sd"])
        self.assertFalse(np.allclose(base["scores"], second["scores"]))
        train_changed = copy.deepcopy(self.prepared)
        train_changed["training_vectors"][2] = train_changed["training_vectors"][2][::-1].copy()
        third = fit_pair_state(train_changed, self.pair, self.lags, compressor)
        self.assertFalse(np.allclose(base["factors"][0], third["factors"][0]))

    def test_surrogates_change_target_only_and_scores_are_fixed(self):
        state = fit_pair_state(self.prepared, self.pair, self.lags, CPCompressor(2, SETTINGS))
        surrogate = np.exp(np.random.default_rng(3).normal(0, .3, self.prepared["amplitudes"].shape[1]))
        x1, y1, c1 = cp_estimator_inputs(self.pair, state, scalar_future=True)
        x2, y2, c2 = cp_estimator_inputs(self.pair, state, target_envelope=surrogate, scalar_future=True)
        yp = self.pair["yp"].shape[1]
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(c1[:, yp:], c2[:, yp:])
        self.assertFalse(np.array_equal(c1[:, :yp], c2[:, :yp]))
        self.assertEqual(c1.shape[1], yp + 2)
        self.assertEqual(len(state["scores"]), len(self.pair["t"]))

    def test_cp_failure_is_unavailable_with_reason_not_zero(self):
        bad = dict(SETTINGS, lag_step=500, lag_step_max=None)
        out = cp_pair_inference(self.prepared, self.pair, self.lags, 2, bad, {"n": None},
                                scalar_future=True, seed=1)
        self.assertFalse(out["available"])
        self.assertEqual(out["cp_reason"], "lag_range_too_small")
        self.assertNotIn("observed", out)
        const = copy.deepcopy(self.prepared)
        const["training_vectors"][2][:] = 1.0
        out = cp_pair_inference(const, self.pair, self.lags, 2, SETTINGS, {}, scalar_future=True, seed=1)
        self.assertEqual(out["cp_reason"], "constant_feature")

    def test_cp_arm_produces_p_value_with_draws(self):
        draws = [np.random.default_rng(i).normal(0, .2, self.prepared["amplitudes"].shape[1]) for i in range(3)]
        out = ksg_arm_inference("ng_free_cp2", self.prepared, self.pair, self.lags, {"d": draws},
                                scalar_future=True, seed=5, settings=SETTINGS)
        self.assertTrue(out["available"] and out["nulls"]["d"]["available"])
        self.assertEqual(out["observed"]["joint_dimension"], 2 + 1 + self.pair["yp"].shape[1] + 2)
        self.assertIn(out["nulls"]["d"]["p_value"], [k / 4 for k in range(1, 5)])

    def test_existing_arms_unchanged_by_registry(self):
        from validate_continuous_joint_te import continuous_inference
        direct = continuous_inference(self.pair, "full", {}, scalar_future=True, seed=9)
        via = ksg_arm_inference("ng_free", self.prepared, self.pair, self.lags, {},
                                scalar_future=True, seed=9, settings=SETTINGS)
        self.assertEqual(direct["observed"], via["observed"])
        self.assertEqual(set(KSG_ARMS), {"ng_free", "ng_free_pca2", "ng_free_pca3",
                                         "ng_free_cp2", "ng_free_cp3"})
        self.assertIn("cp", COMPRESSORS)
        pca2 = ksg_arm_inference("ng_free_pca2", self.prepared, self.pair, self.lags, {},
                                 scalar_future=True, seed=9, settings=SETTINGS)
        self.assertEqual(pca2["observed"]["joint_dimension"], 2 + 1 + 2 + 2)

    def test_too_few_conditioners_is_reasoned_nan(self):
        small = pair_inputs(build(), 0, 1)
        prepared = copy.deepcopy(self.prepared)
        keep = [0, 1]
        prepared["vectors"] = [prepared["vectors"][i] for i in keep]
        prepared["training_vectors"] = [prepared["training_vectors"][i] for i in keep]
        with self.assertRaises(CPError) as ctx:
            conditioner_tensor(prepared["vectors"], prepared, 0, 1, self.lags, SETTINGS)
        self.assertEqual(ctx.exception.reason, "no_conditioners")
        self.assertIsNotNone(small)


if __name__ == "__main__":
    unittest.main()
