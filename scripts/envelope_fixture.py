"""Known envelope-domain edge with exactly separated Hilbert sidebands."""
import numpy as np
from scipy.signal import hilbert


def make_envelope_fixture(seed, n_samples, lag=25):
    # Transform/transfer unit control, not a physiological fNIRS measurement model.
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.normal(size=(5, n_samples)), axis=1)
    cutoff = max(2, n_samples // 20)
    spectrum[:, cutoff+1:] = 0
    spectrum[:, 0] = 0
    deviations = np.fft.irfft(spectrum, n=n_samples, axis=1)
    deviations /= deviations.std(axis=1, keepdims=True)
    deviations[1] += .8 * np.roll(deviations[0], lag)
    envelopes = deviations + 1 + np.max(np.abs(deviations))
    carrier = n_samples // 4
    phases = rng.uniform(0, 2*np.pi, (5, 1))
    x = envelopes * np.cos(2*np.pi*carrier*np.arange(n_samples)[None, :]/n_samples + phases)
    error = float(np.max(np.abs(np.abs(hilbert(x, axis=1)) - envelopes)))
    if error > 1e-9:
        raise ValueError('Envelope-native fixture failed Hilbert reconstruction.')
    truth = np.zeros((5, 5), dtype=bool)
    truth[0, 1] = True
    return x, truth, ~np.eye(5, dtype=bool), {
        'case': 'envelope_modulated_edge', 'seed': seed, 'n_samples': n_samples, 'sfreq_hz': 25.,
        'lag_samples': lag, 'edges': [(0, 1, lag, .8)],
        'truth_domain': 'amplitude_envelopes', 'carrier_bin': carrier,
        'modulation_cutoff_bin': cutoff, 'hilbert_reconstruction_max_error': error,
        'scope': 'Exact envelope control; carrier outside physiological fNIRS passband.'}
