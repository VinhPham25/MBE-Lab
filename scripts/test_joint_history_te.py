"""Independent-history and conditional-target regression checks."""
import copy
import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import yaml

from validate_te_toy import ROOT, TE, load_module
from validate_te_baseline import entropy, make_fixture

logging.disable(logging.CRITICAL)
p4 = load_module('joint_test_p4', TE / 'phase_4/14_amplitude_dste.py')
ete = load_module('joint_test_ete', TE / '11_symbolic_ete_core.py')
from conditional_te import lag_profiles
from joint_history_te import independent_trial_window, select_history_lags, target_bootstrap_pair


class JointHistoryTests(unittest.TestCase):
    def config(self):
        config = yaml.safe_load((ROOT / 'config.yaml').read_text())
        config['stage_e_transfer_entropy']['phase_4']['ete']['n_surrogates'] = 39
        return config

    def test_correct_mediator_history_removes_indirect_binary_information(self):
        rng = np.random.default_rng(1)
        x = rng.integers(0, 2, 10000)
        mediator, target = np.roll(x, 25), np.roll(x, 50)
        aligned = np.roll(mediator, 25)  # Z_aligned[t] = M[t-25].
        wrong = np.roll(mediator, 50)
        good = lag_profiles(x, target, [aligned], 2, [50], 'target', target_start=300)[0, 0]
        bad = lag_profiles(x, target, [wrong], 2, [50], 'target', target_start=300)[0, 0]
        self.assertAlmostEqual(good, 0., places=12)
        self.assertAlmostEqual(bad, np.log(2), delta=.005)

    def test_known_modulation_envelope_is_reconstructed_before_estimation(self):
        t = np.arange(1024)
        envelope = 3 + .4*np.cos(2*np.pi*3*t/1024) + .2*np.sin(2*np.pi*5*t/1024)
        signal = envelope * np.cos(2*np.pi*128*t/1024)
        actual, _ = p4.extract_amplitude_matrix(np.tile(signal, (5, 1)), self.config())
        expected = (envelope-envelope.mean())/envelope.std()
        np.testing.assert_allclose(actual, np.tile(expected, (5, 1)), atol=1e-12)

    def test_batched_target_bootstrap_kernel_matches_independent_entropy(self):
        rng = np.random.default_rng(2)
        x = rng.integers(0, 3, 3000)
        targets = rng.integers(0, 3, (3, 3000))
        z = rng.integers(0, 3, 3000)
        profiles = lag_profiles(x, targets, [z], 3, [3, 7], 'target', target_start=10)
        for batch in range(3):
            for column, lag in enumerate([3, 7]):
                y = targets[batch, 10:]
                source = x[10-lag:-lag]
                context = [targets[batch, 9:-1], z[10:]]
                expected = entropy(y, *context)+entropy(source, *context)-entropy(*context)-entropy(y, source, *context)
                self.assertAlmostEqual(profiles[batch, column], expected, places=12)

    def test_history_selection_uses_training_data(self):
        rng = np.random.default_rng(3)
        amp = rng.normal(size=(3, 1351))
        amp[1] = np.roll(amp[0], 25)
        lags, _, _ = select_history_lags(amp, 300, 2)
        self.assertEqual(lags[0, 1], 25)

    def test_fitted_histories_and_quantizer_do_not_change_with_test_target(self):
        cfg = self.config()
        train = np.random.default_rng(4).normal(size=(5, 1351))
        evaluation = np.random.default_rng(5).normal(size=(5, 1351))
        _, _, before = p4.compute_amplitude_conditional_dste_matrix(evaluation, cfg, history_training_data=train)
        evaluation[1] = np.roll(evaluation[0], 85)
        _, _, after = p4.compute_amplitude_conditional_dste_matrix(evaluation, cfg, history_training_data=train)
        np.testing.assert_array_equal(before['history_lags'], after['history_lags'])
        np.testing.assert_array_equal(before['codebook'], after['codebook'])
        for pair, info in before['pair_diagnostics'].items():
            np.testing.assert_array_equal(info['pca_meta']['feature_loadings'], after['pair_diagnostics'][pair]['pca_meta']['feature_loadings'])

    def test_selected_source_lag_is_independent_not_evaluation_maximum(self):
        cfg = self.config()
        train, _, _, _ = make_fixture('one_edge', 102000, 1351)
        evaluation, _, _, _ = make_fixture('one_edge', 2000, 1351)
        raw, delays, meta = p4.compute_amplitude_conditional_dste_matrix(evaluation, cfg, history_training_data=train)
        chosen = int(meta['history_lags'][0, 1])
        self.assertEqual(int(delays[0, 1]), chosen)
        self.assertAlmostEqual(raw[0, 1], meta['te_profiles'][0, 1][chosen-1], places=12)
        self.assertEqual(meta['source_lag_selection'], 'independent_training')

    def test_conditional_null_keeps_source_conditioner_paths_unchanged(self):
        cfg = self.config()
        train, _, _, _ = make_fixture('chain', 102000, 1351)
        evaluation, _, _, _ = make_fixture('chain', 2000, 1351)
        _, _, meta = p4.compute_amplitude_conditional_dste_matrix(evaluation, cfg, history_training_data=train)
        original = copy.deepcopy(meta)
        result = target_bootstrap_pair(meta, 0, 2, cfg['stage_e_transfer_entropy']['phase_4']['ete'], 300, 42)
        self.assertTrue(result['model']['source_conditioner_paths_unchanged'])
        np.testing.assert_array_equal(meta['log_envelopes'], original['log_envelopes'])
        np.testing.assert_array_equal(meta['symbol_seqs'], original['symbol_seqs'])
        for key in original['conditioner_symbols_per_pair']:
            np.testing.assert_array_equal(meta['conditioner_symbols_per_pair'][key], original['conditioner_symbols_per_pair'][key])
        self.assertTrue(np.isfinite(result['null_distribution']).all())
        self.assertGreaterEqual(result['p_value'], 1/40)
        self.assertEqual(result['selected_lag'], int(meta['history_lags'][0, 2]))

    def test_missing_training_returns_unavailable_inference(self):
        x = np.random.default_rng(6).normal(size=(5, 1351))
        matrices, meta = ete.compute_symbolic_ete_matrix(p4.compute_amplitude_conditional_dste_matrix, x, self.config())
        self.assertFalse(matrices['valid_edge_mask'].any())
        self.assertTrue(all(info['invalid_reason']=='independent_history_training_required' for info in meta['pair_meta'].values()))

    def test_identical_training_and_test_is_rejected(self):
        x = np.random.default_rng(7).normal(size=(5, 1351))
        with self.assertRaises(ValueError):
            p4.compute_amplitude_conditional_dste_matrix(x, self.config(), history_training_data=x.copy())

    def test_independent_trial_selection_excludes_overlapping_trials(self):
        values = np.arange(5*5000).reshape(5, 5000)
        training, name = independent_trial_window(values, [(0, 1500), (500, 2000), (2500, 4500)], 0, 1351)
        self.assertEqual(name, 'Tr_3')
        np.testing.assert_array_equal(training, values[:, 2500:3851])
        self.assertEqual(independent_trial_window(values, [(0, 1500)], 0, 1351), (None, None))

    def test_two_pcs_require_supported_alphabet_and_preserve_missing_rois(self):
        cfg = self.config()
        cfg['stage_e_transfer_entropy']['phase_4']['conditional_pca']['n_components'] = 2
        cfg['stage_e_transfer_entropy']['phase_4']['k0_max'] = 4
        x = np.random.default_rng(8).normal(size=(5, 1351))
        training = np.random.default_rng(9).normal(size=(5, 1351))
        matrix, _, _ = p4.compute_amplitude_conditional_dste_matrix(x, cfg, history_training_data=training)
        self.assertTrue(np.isnan(matrix[~np.eye(5, dtype=bool)]).all())
        cfg['stage_e_transfer_entropy']['phase_4']['k0_max'] = 3
        x[4] = np.nan
        matrix, _, meta = p4.compute_amplitude_conditional_dste_matrix(x, cfg, history_training_data=training)
        self.assertTrue(np.isnan(matrix[4, :4]).all())
        self.assertTrue(np.isfinite(matrix[:4, :4]).all())
        self.assertTrue(all(len(z)==2 for z in meta['conditioner_symbols_per_pair'].values()))

    def test_subject_runner_supplies_another_trial_for_training(self):
        runner = load_module('joint_subject_runner', TE / 'phase_4/19_amplitude_ete.py')
        cfg = self.config()
        cfg['stage_e_transfer_entropy']['phase_4']['ete']['n_surrogates'] = 9
        data = np.random.default_rng(11).normal(size=(5, 2702))
        with TemporaryDirectory() as directory:
            utilities = SimpleNamespace(
                get_te_output_dir=lambda *args, **kwargs: Path(directory),
                get_connection_labels=lambda: list(range(20)),
                load_or_extract_roi_signals=lambda *args, **kwargs: (data, ['LPFC', 'CPFC', 'RPFC', 'LM1', 'SMA'], 25.),
                load_preprocessed_fif=lambda *args, **kwargs: object())
            runner._get_utils_te = lambda: utilities
            runner._get_amplitude_dste_mod = lambda: p4
            runner._get_ete_core = lambda: ete
            runner._get_seg_mod = lambda: SimpleNamespace(get_trial_segments=lambda *args, **kwargs: [(0, 1350), (1351, 2701)])
            result = runner.process_subject_amplitude_ete('R1', config=cfg, n_windows_limit=1)
            self.assertEqual(result['Tr_1']['Win_1']['conditioning_metadata']['history_training_trial_id'], 'Tr_2')
            self.assertEqual(result['Tr_2']['Win_1']['conditioning_metadata']['history_training_trial_id'], 'Tr_1')
            self.assertTrue(np.isfinite(result['Tr_1']['Win_1']['p_value']).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
