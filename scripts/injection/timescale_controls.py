"""Paired, HRF-convolved fNIRS controls for the signed/envelope timescale study.

Known neural edges are structural hypotheses, not assumed representation CMI
graphs. All calibration constants are frozen from independent training data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, hilbert, lfilter, sosfilt, sosfiltfilt

from injection.run_history_calibration import History, history_pair, matrices
from injection.run_representation_pilot import common_exclusion
from injection.run_smooth_representation_controls import ar_coefficients, unit_innovation
from simulation.network_sim import canonical_hrf

FS, N, WARMUP, LAG = 25, 1351, 2000, 50
GAPS = (1, 5, 12, 25, 50)  # 40 ms, 200 ms, 480 ms, 1 s, 2 s on the 25 Hz grid
COUPLINGS = (0., .35, 1.4)
PAIRS = ((0, 1), (1, 0), (3, 4))
SOS = butter(3, .5, fs=FS, output="sos")


@dataclass
class Recording:
    neural: np.ndarray
    common: np.ndarray
    nuisance: np.ndarray
    measurement: np.ndarray
    kernels: list
    gains: np.ndarray
    offsets: np.ndarray
    raw: np.ndarray
    processed: np.ndarray

    @property
    def window(self):
        return self.processed[:, -N:]


def subject_spec(seed):
    rng = np.random.default_rng([20261114, 1100, seed])
    return dict(hrf_shifts=rng.uniform(0., 1., 5), physiology_gains=rng.uniform(.15, .45, 5),
                drift_gains=rng.uniform(.08, .22, 5))


def lowpass(values, causal=False):
    return sosfilt(SOS, values, axis=-1) if causal else sosfiltfilt(SOS, values, axis=-1)


def representation(values, kind):
    if kind == "signed":
        return np.asarray(values).copy()
    if kind == "envelope":
        return np.abs(hilbert(values, axis=-1))
    raise ValueError(kind)


def recording(seed, split, coupling, spec=None, calibration=None):
    """Heterogeneous causal HRFs, observed/hidden neural drivers, hidden physiology.

    The final offline low-pass intentionally matches the existing research
    measurement path. No within-evaluation normalization is performed.
    """
    spec = subject_spec(seed) if spec is None else spec
    rng = np.random.default_rng([20261114, 1115, seed, split])
    size = N + WARMUP
    z = lfilter([np.sqrt(1 - .5**2)], [1, -.5], rng.normal(size=(3, size)), axis=1)
    hidden = lfilter([np.sqrt(1 - .9**2)], [1, -.9], rng.normal(size=size))
    common = .25 * np.r_[0., z[0, :-1]] + .25 * np.r_[np.zeros(25), hidden[:-25]]
    source = lfilter([1.], [1., -.5], common + np.sqrt(.75) * rng.normal(size=size))
    delayed = np.r_[np.zeros(LAG), source[:-LAG]]
    target = lfilter([1.], [1., -.5], common + coupling * delayed + np.sqrt(.75) * rng.normal(size=size))
    neural = np.vstack([source, target, z])
    physiology = []
    for frequency, weight in ((.1, 1.), (.25, .7), (1., .5)):
        ar = ar_coefficients(.98, frequency)
        physiology.append(weight * lfilter([unit_innovation(ar)], np.r_[1., -ar], rng.normal(size=size)))
    physiology = np.sum(physiology, axis=0) / np.sqrt(1. + .7**2 + .5**2)
    drift = lfilter([np.sqrt(1 - .999**2)], [1., -.999], rng.normal(size=size))
    nuisance = spec["physiology_gains"][:, None] * physiology + spec["drift_gains"][:, None] * drift
    measurement = .3 * rng.normal(size=(5, size))
    kernels = [canonical_hrf(shift_s=float(shift)) for shift in spec["hrf_shifts"]]
    hbo = np.array([fftconvolve(row, kernel)[:size] for row, kernel in zip(neural, kernels)])
    if calibration is None:
        gains = 1 / hbo[:, -N:].std(axis=1)
        offsets = hbo[:, -N:].mean(axis=1)
    else:
        gains, offsets = calibration
    raw = (hbo - offsets[:, None]) * gains[:, None] + nuisance + measurement
    return Recording(neural, common, nuisance, measurement, kernels,
                     np.array(gains, copy=True), np.array(offsets, copy=True), raw, lowpass(raw))


def paired_recordings(seed, coupling, subject=None, split=0):
    spec = subject_spec(seed if subject is None else subject)
    baseline = recording(seed, split, 0., spec)
    calibration = baseline.gains, baseline.offsets
    training = baseline if coupling == 0 else recording(seed, split, coupling, spec, calibration)
    evaluation = recording(seed, split + 1, coupling, spec, calibration)
    exclusion, delays = common_exclusion(baseline.window)
    return training, evaluation, exclusion, delays


def oracle_target(evaluation, rng):
    """No direct neural source term; retain every latent shared influence.

    This oracle has information unavailable on real data. It supplies an ideal
    structural-null reference, not an implementable fitted-null solution.
    """
    size = evaluation.processed.shape[1]
    target = lfilter([1.], [1., -.5], evaluation.common + np.sqrt(.75) * rng.normal(size=size))
    hbo = fftconvolve(target, evaluation.kernels[1])[:size]
    raw = ((hbo - evaluation.offsets[1]) * evaluation.gains[1] + evaluation.nuisance[1]
           + .3 * rng.normal(size=size))
    return lowpass(raw)[-N:]


def make_pair(evaluation, training, kind, gap, source=0, target=1):
    order = [source, target, *[i for i in range(5) if i not in (source, target)]]
    ev = representation(evaluation[order], kind)
    tr = representation(training[order], kind)
    history = History(f"embedded_conditional_gap{gap}", 2, True, gap)
    return history_pair(ev, tr, history, LAG)


def leakage_audit(seed=19901):
    rng = np.random.default_rng(seed)
    original = rng.normal(size=N)
    changed = original.copy()
    cut = N // 2
    changed[cut + 1:] += 3 * rng.normal(size=N - cut - 1)
    rows = []
    for causal in (False, True):
        for kind in ("signed", "envelope"):
            a, b = [representation(lowpass(x, causal=causal), kind) for x in (original, changed)]
            for gap in GAPS:
                past = cut - gap
                rows.append(dict(filter="causal" if causal else "offline_zero_phase", representation=kind,
                                 gap_samples=gap, gap_seconds=gap / FS, perturbed_after=cut,
                                 past_feature_sample=past, raw_past_identical=True,
                                 feature_absolute_change=float(abs(a[past] - b[past])),
                                 maximum_past_change=float(np.max(np.abs(a[:cut + 1] - b[:cut + 1])))))
    return rows
