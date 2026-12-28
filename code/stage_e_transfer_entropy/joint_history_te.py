"""Joint envelope TE with independently fitted history and score representations.

The conditional target bootstrap is a fitted-model approximation, not an exact
conditional randomization test. Its calibration is evaluated on held-out data.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert
import hashlib

from conditional_te import lag_profiles, MIN_SAMPLES_PER_CELL


def independent_trial_window(data, segments, trial_index, window_size):
    """Return a nonoverlapping window from another trial, or explicit absence."""
    onset, offset = segments[trial_index]
    for index, (start, end) in enumerate(segments):
        if index == trial_index or not (end < onset or start > offset):
            continue
        if end-start+1 >= window_size:
            return data[:, start:start+window_size], f'Tr_{index+1}'
    return None, None


def _normalize(x):
    scale = x.std(axis=-1, keepdims=True)
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(scale, 1e-12)


def _ar_order(x, start, maximum=8):
    t = np.arange(start, len(x))
    best = (float('inf'), 1)
    for order in range(1, maximum + 1):
        design = np.column_stack([np.ones(len(t)), *(x[t-j] for j in range(1, order+1))])
        residual = x[t] - design @ np.linalg.lstsq(design, x[t], rcond=None)[0]
        bic = len(t) * np.log(max(float(residual @ residual) / len(t), 1e-12)) + design.shape[1] * np.log(len(t))
        best = min(best, (bic, order))
    return best[1]


def select_history_lags(amplitudes, u_max, span, *, maximum_ar_order=8):
    """Select one lag per other ROI using partial correlation on training only.

    Own-past AR orders are selected by BIC. Every conditioning region is retained;
    this selection determines alignment, not separate conditional TE estimates.
    """
    n_rois, length = amplitudes.shape
    t = np.arange(u_max + span, length)
    if len(t) < 100:
        raise ValueError('Insufficient independent history-training samples.')
    lags = np.zeros((n_rois, n_rois), dtype=int)
    orders = []
    strengths = np.zeros_like(lags, dtype=float)
    for target in range(n_rois):
        order = _ar_order(amplitudes[target], int(t[0]), maximum=maximum_ar_order)
        orders.append(order)
        own = np.column_stack([np.ones(len(t)), *(amplitudes[target, t-j] for j in range(1, order+1))])
        q, _ = np.linalg.qr(own, mode='reduced')
        y = amplitudes[target, t]
        y = y - q @ (q.T @ y)
        for region in range(n_rois):
            if region == target:
                continue
            candidates = amplitudes[region, t[:, None] - np.arange(1, u_max+1)]
            residual = candidates - q @ (q.T @ candidates)
            covariance = residual.T @ y
            score = covariance ** 2 / np.maximum((residual ** 2).sum(axis=0) * (y @ y), 1e-20)
            best = int(np.argmax(score))
            lags[region, target] = best + 1
            strengths[region, target] = score[best]
    return lags, orders, strengths


def _pca_fit_apply(train, test, n_components, k0):
    if not 1 <= n_components <= min(train.shape[1], len(train)-1):
        raise ValueError('Invalid conditioning PCA component count.')
    mean = train.mean(axis=0)
    _, singular, vectors = np.linalg.svd(train - mean, full_matrices=False)
    vectors = vectors[:n_components].copy()
    for row in vectors:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    scores_train = (train - mean) @ vectors.T
    scores_test = (test - mean) @ vectors.T
    symbols = []
    for j in range(n_components):
        edges = np.unique(np.quantile(scores_train[:, j], np.arange(1, k0) / k0))
        symbols.append(np.searchsorted(edges, scores_test[:, j], side='right'))
    evr = singular[:n_components] ** 2 / max(float(np.sum(singular**2)), 1e-20)
    return symbols, {'cumulative_explained_variance': float(evr.sum()),
        'explained_variance_ratio': evr, 'feature_loadings': vectors, 'feature_mean': mean,
        'n_components': n_components}


def compute_aligned_matrix(data, config, roi_names, training_data, amplitude_module):
    """Fit all adaptive histories/quantizers on a separate input window."""
    cfg = config.get('stage_e_transfer_entropy', {})
    signal = cfg.get('signal', {})
    p4 = cfg.get('phase_4', {})
    u_max = int(signal.get('u_max', 300))
    d = int(signal.get('embedding_dimension', 2))
    training_independent = training_data is not None
    train = np.asarray(training_data if training_independent else data, dtype=float)
    if train.ndim != 2 or train.shape[0] != len(data):
        raise ValueError('Independent training data must have the same ROI rows.')
    if training_independent and (np.shares_memory(data, train)
            or (train.shape == data.shape and np.array_equal(train, data, equal_nan=True))):
        raise ValueError('History training and evaluation inputs must be separate windows.')
    for values in (data, train):
        partial = np.any(np.isfinite(values), axis=1) & ~np.all(np.isfinite(values), axis=1)
        if np.any(partial):
            raise ValueError('Partially missing ROI signals require upstream handling.')
    valid = np.all(np.isfinite(data), axis=1) & np.all(np.isfinite(train), axis=1)
    indices = np.flatnonzero(valid).tolist()
    raw = np.full((len(data), len(data)), np.nan)
    delays = raw.copy()
    np.fill_diagonal(raw, 0.)
    np.fill_diagonal(delays, 0.)
    names = roi_names or [str(i) for i in range(len(data))]
    metadata = {'symbol_seqs': [], 'valid_indices': indices, 'valid_roi_mask': valid,
        'valid_edge_mask': np.zeros_like(raw, dtype=bool), 'k0': int(p4.get('k0_max', 4)),
        'n_pairs_fallback': 0, 'n_pairs_total': 0, 'mean_sparsity_pct': float('nan'),
        'mean_count_occupied': float('nan'), 'conditioning_mode': 'history_aligned_pca',
        'te_profiles': {}, 'conditioner_symbols_per_pair': {}, 'pair_diagnostics': {},
        'z_composite_per_pair': {}, 'history_training_independent': training_independent,
        'conditioner_alignment': 'target', 'history_lags': [], 'codebook': None,
        'conditioning_config_hash': None, 'nDis': float('nan'), 'tau_list': []}
    if len(indices) < 2:
        return raw, delays, metadata
    amp, _ = amplitude_module.extract_amplitude_matrix(data[indices], config)
    train_amp, train_taus = amplitude_module.extract_amplitude_matrix(train[indices], config)
    train_symbols, sym = amplitude_module.symbolise_multivariate_amplitude(
        train_amp, train_taus, config, [names[i] for i in indices])
    tau = int(sym['tau_min'])
    span = (d-1) * tau
    if min(amp.shape[1], train_amp.shape[1]) <= span + u_max:
        raise ValueError('Insufficient samples for aligned histories.')
    embed = amplitude_module._get_core().uniform_embed
    embedded = [embed(row, d=d, tau=tau) for row in amp]
    embedded_train = [embed(row, d=d, tau=tau) for row in train_amp]
    length = len(embedded[0])
    test_t = np.arange(u_max, length)
    train_t = np.arange(u_max, len(embedded_train[0]))
    lags, orders, strengths = select_history_lags(
        train_amp, u_max, span,
        maximum_ar_order=int(signal.get('history_ar_max_order', 8)))
    quantize = amplitude_module._get_utils_te().quantise_to_symbols
    symbols = [quantize(row, sym['codebook']) for row in embedded]
    n_components = int(p4.get('conditional_pca', {}).get('n_components', 1))
    for src in range(len(indices)):
        for tgt in range(len(indices)):
            if src == tgt:
                continue
            conditioners = [i for i in range(len(indices)) if i not in (src, tgt)]
            pca_meta = None
            z_symbols = []
            if conditioners:
                fit = np.hstack([embedded_train[i][train_t-lags[i, tgt]] for i in conditioners])
                evaluate = np.hstack([embedded[i][test_t-lags[i, tgt]] for i in conditioners])
                if p4.get('conditional_pca', {}).get('enabled', True):
                    z_values, pca_meta = _pca_fit_apply(fit, evaluate, n_components, sym['k0'])
                else:
                    z_values = [quantize(embedded[i][test_t-lags[i, tgt]], sym['codebook'])
                                for i in conditioners]
                for z in z_values:
                    padded = np.zeros(length, dtype=int)
                    padded[test_t] = z
                    z_symbols.append(padded)
            profile = lag_profiles(symbols[src], symbols[tgt], z_symbols, sym['k0'],
                                   range(1, u_max+1), conditioner_alignment='target')[0]
            available = bool(np.isfinite(profile).all())
            # The source lag is selected on the independent training window too.
            # Do not search the evaluation data again and call that prespecified.
            delay = int(lags[src, tgt]) if available else 0
            orig_src, orig_tgt = indices[src], indices[tgt]
            raw[orig_src, orig_tgt] = float(profile[delay-1]) if available else np.nan
            delays[orig_src, orig_tgt] = delay if available else np.nan
            metadata['te_profiles'][src, tgt] = profile
            metadata['conditioner_symbols_per_pair'][src, tgt] = z_symbols
            metadata['pair_diagnostics'][src, tgt] = {'valid': available,
                'invalid_reason': None if available else 'insufficient_joint_table_samples',
                'n_conditioners': len(z_symbols), 'table_shape': (sym['k0'],)*(3+len(z_symbols)),
                'conditioner_roi_names': [names[indices[i]] for i in conditioners],
                'conditioner_lags': {names[indices[i]]: int(lags[i, tgt]) for i in conditioners},
                'source_lag': int(lags[src, tgt]),
                'target_lags': [1], 'pca_meta': pca_meta}
    from utils_te import compute_conditioning_config_hash
    metadata.update({'symbol_seqs': symbols, 'codebook': sym['codebook'], 'k0': sym['k0'],
        'k0_pre_clamp': sym['k0_pre_clamp'], 'nDis': sym['nDis'], 'tau_list': train_taus,
        'embedding_delay': tau, 'embedding_dimension': d, 'history_lags': lags,
        'target_ar_orders': orders, 'history_strengths': strengths,
        'source_lag_selection': 'independent_training',
        'history_training_sha256': hashlib.sha256(np.ascontiguousarray(train).tobytes()).hexdigest(),
        'evaluation_sha256': hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest(),
        'valid_edge_mask': np.isfinite(raw) & ~np.eye(len(data), dtype=bool),
        'n_pairs_total': len(indices)*(len(indices)-1),
        'conditioning_config_hash': compute_conditioning_config_hash(config, 'phase_4', sym['k0']),
        'amplitudes': amp,
        'log_envelopes': _normalize(np.log(np.maximum(np.abs(hilbert(data[indices], axis=1)), 1e-12))),
        'log_envelope_mean': np.log(np.maximum(np.abs(hilbert(data[indices], axis=1)), 1e-12)).mean(axis=1),
        'log_envelope_std': np.log(np.maximum(np.abs(hilbert(data[indices], axis=1)), 1e-12)).std(axis=1)})
    return raw, delays, metadata


def target_bootstrap_pair(metadata, src, tgt, ete_params, u_max, seed):
    """Reduced log-envelope AR/block-residual target bootstrap with fixed X/Z.

    Histories and representations were fit independently. Reduced coefficients
    are fit under the null on the evaluation window; bootstrap residual blocks
    preserve short remaining serial dependence. Model validity is empirical.
    """
    if not metadata.get('history_training_independent', False):
        raise ValueError('Conditional inference requires independent history training data.')
    rng = np.random.default_rng(seed)
    n_surrogates = int(ete_params.get('n_surrogates', 500))
    if n_surrogates < 1:
        raise ValueError('At least one surrogate is required.')
    if ete_params.get('p_value_alternative', 'greater') != 'greater':
        raise ValueError('Conditional target bootstrap supports upper-tail TE tests.')
    if ete_params.get('floor_estimator', 'mean') not in ('mean', 'median'):
        raise ValueError('floor_estimator must be mean or median.')
    logs = metadata['log_envelopes']
    tau = int(metadata['embedding_delay'])
    d = int(metadata['embedding_dimension'])
    span = (d-1)*tau
    start = span + u_max
    t = np.arange(start, logs.shape[1])
    conditioners = [i for i in range(len(logs)) if i not in (src, tgt)]
    exog = [np.ones(len(t))]
    for region in conditioners:
        lag = int(metadata['history_lags'][region, tgt])
        exog.extend(logs[region, t-lag-j*tau] for j in range(d))
    exog = np.column_stack(exog)
    order = int(metadata['target_ar_orders'][tgt])
    # Reject unstable fits by reducing the nuisance AR order, retaining all Z.
    while True:
        own = np.column_stack([logs[tgt, t-j] for j in range(1, order+1)])
        design = np.column_stack([exog, own])
        coef = np.linalg.lstsq(design, logs[tgt, t], rcond=None)[0]
        ar = coef[-order:]
        companion = np.zeros((order, order))
        companion[0] = ar
        if order > 1:
            companion[1:, :-1] = np.eye(order-1)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius < .999 or order == 1:
            break
        order -= 1
    if radius >= .999:
        raise ValueError('Unstable reduced target model.')
    residual = logs[tgt, t] - design @ coef
    residual -= residual.mean()
    # Finite-rank correction restores innovation variance after fitting nuisance terms.
    residual *= np.sqrt(len(t) / max(1, len(t)-np.linalg.matrix_rank(design)))
    block_length = max(2, int(np.ceil(len(residual)**(1/3))))
    blocks = rng.integers(0, len(residual), (n_surrogates, int(np.ceil(len(t)/block_length))))
    indices = (np.repeat(blocks, block_length, axis=1)[:, :len(t)]
               + np.arange(len(t))[None, :] % block_length) % len(residual)
    innovations = residual[indices]
    simulated = np.broadcast_to(logs[tgt], (n_surrogates, logs.shape[1])).copy()
    baseline = exog @ coef[:-order]
    for j, time in enumerate(t):
        simulated[:, time] = (baseline[j] + simulated[:, time-np.arange(1, order+1)] @ ar
                              + innovations[:, j])
    log_values = (simulated * metadata['log_envelope_std'][tgt]
                  + metadata['log_envelope_mean'][tgt])
    if np.max(np.abs(log_values)) > 700:
        raise ValueError('Nonfinite conditional target simulation.')
    envelopes = _normalize(np.exp(log_values))
    target_vectors = np.stack([envelopes[:, span-j*tau:envelopes.shape[1]-j*tau]
                               for j in range(d)], axis=-1)
    codebook = metadata['codebook']
    distance = ((target_vectors[:, :, None, :] - codebook[None, None, :, :])**2).sum(axis=-1)
    target_symbols = np.argmin(distance, axis=2)
    source = metadata['symbol_seqs'][src]
    target = metadata['symbol_seqs'][tgt]
    z = metadata['conditioner_symbols_per_pair'][src, tgt]
    selected = int(metadata['history_lags'][src, tgt])
    actual = lag_profiles(source, target, z, len(codebook), [selected], 'target', target_start=u_max)[0]
    null_profiles = lag_profiles(source, target_symbols, z, len(codebook), [selected], 'target', target_start=u_max)
    distribution = null_profiles[:, 0]
    raw = float(actual[0])
    mean = float(distribution.mean())
    std = float(distribution.std(ddof=1)) if n_surrogates > 1 else 0.
    floor = float(np.median(distribution)) if ete_params.get('floor_estimator') == 'median' else mean
    effect = raw - floor
    if ete_params.get('clip_negative', False):
        effect = max(0., effect)
    return {'raw_te': raw, 'ete': effect, 'null_mean': mean, 'null_std': std,
        'p_value': float((1+np.count_nonzero(distribution >= raw))/(n_surrogates+1)),
        'z_score': (raw-mean)/std if std > 1e-12 else np.nan,
        'null_distribution': distribution, 'n_surrogates': n_surrogates,
        'valid': True, 'invalid_reason': None, 'fallback': False,
        'n_surrogate_fallbacks': 0, 'null_statistic': 'conditional_target_independent_lag',
        'selected_lag': selected,
        'model': {'order': order, 'spectral_radius': radius, 'block_length': block_length,
                  'n_fit_samples': len(t), 'n_predictors': design.shape[1],
                  'source_conditioner_paths_unchanged': True}}
