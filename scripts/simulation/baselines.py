"""Linear baselines for the simulation benchmark.

stage_d_gc        Stage D linear GC exactly as on real data (bivariate VAR(20), spectral GC
                  averaged over 0.01-0.07 Hz) -> (n, n) values, no p-values.
lagged_gc_test    conditional time-domain GC: target ~ own past + every conditioner's past at
                  a sparse lag grid; tests the source block against circular-shift surrogates.
screen_parents    per target, rank candidate sources by bivariate lagged-GC F statistic;
                  the top-k define the conditioning set at large node counts.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parents[2]
OWN_LAGS = tuple(range(1, 11))        # samples at 25 Hz
CROSS_LAGS = (25, 38, 50, 63, 75)     # 1.0 to 3.0 s, the planted lag range
_GC = None


def _gc_module():
    global _GC
    if _GC is None:
        spec = importlib.util.spec_from_file_location("gc03_sim", ROOT / "code/stage_d_granger/03_linear_gc.py")
        _GC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_GC)
    return _GC


def stage_d_gc(Y, order=20, f_low=0.01, f_high=0.07):
    gc = _gc_module()
    freq = np.round(np.arange(0.0, 0.1001, 0.01), 4)
    GW = gc.compute_pairwise_gc(np.asarray(Y, float), order=order, freq=freq, sfreq=25.0)
    M = gc.average_gc_over_band(GW, freq, f_low=f_low, f_high=f_high)
    M = np.asarray(M, float)
    np.fill_diagonal(M, 0.0)
    return M


def _lagged(x, lags, start):
    return np.column_stack([x[start - l: len(x) - l] for l in lags])


def _rss(y, X):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    return float(r @ r)


def _gc_stat(y, Xr, rss_r, xs):
    Q, _ = np.linalg.qr(Xr)
    r = xs - Q @ (Q.T @ xs)
    yr = y - Q @ (Q.T @ y)
    beta = np.linalg.lstsq(r, yr, rcond=None)[0]
    rss_f = float(np.sum((yr - r @ beta) ** 2))
    return 0.5 * np.log(rss_r / rss_f) if rss_f > 0 else np.nan


def lagged_gc_test(Y, pairs=None, conditioners=None, n_shifts=99, seed=0, parametric=False):
    """Conditional GC (nats) with a circular-shift surrogate p-value for the source.

    Smooth (HRF-convolved) series make the parametric F-test anti-conservative (spurious
    regression: 20-30% false positives on independent nodes), so by default the source is
    circularly shifted by >= 10 s (n_shifts surrogates), keeping its autocorrelation while
    destroying any coupling. parametric=True returns the F-test p-value instead.
    pairs: iterable of (src, tgt); default all ordered pairs.
    conditioners: optional {tgt: list of nodes} conditioning set (default: all other nodes).
    """
    Y = np.asarray(Y, float)
    Y = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    n, T = Y.shape
    start = max(max(OWN_LAGS), max(CROSS_LAGS))
    pairs = [(s, t) for s in range(n) for t in range(n) if s != t] if pairs is None else list(pairs)
    G, P = np.zeros((n, n)), np.full((n, n), np.nan)
    rng = np.random.default_rng(seed)
    min_shift = int(10 * 25)
    blocks = {}
    for s, t in pairs:
        cond = [c for c in (conditioners[t] if conditioners else range(n)) if c not in (s, t)]
        y = Y[t, start:]
        key = (t, tuple(cond))
        if key not in blocks:
            parts = [np.ones((T - start, 1)), _lagged(Y[t], OWN_LAGS, start)]
            parts += [_lagged(Y[c], CROSS_LAGS, start) for c in cond]
            Xr = np.hstack(parts)
            blocks[key] = (Xr, _rss(y, Xr))
        Xr, rss_r = blocks[key]
        if len(y) - Xr.shape[1] - len(CROSS_LAGS) <= 0:
            continue
        obs = _gc_stat(y, Xr, rss_r, _lagged(Y[s], CROSS_LAGS, start))
        G[s, t] = max(0.0, obs)
        if parametric:
            q, df = len(CROSS_LAGS), len(y) - Xr.shape[1] - len(CROSS_LAGS)
            rss_f = rss_r / np.exp(2 * obs)
            P[s, t] = f_dist.sf(max(0.0, (rss_r - rss_f) / q / (rss_f / df)), q, df)
            continue
        null = [_gc_stat(y, Xr, rss_r, _lagged(np.roll(Y[s], int(rng.integers(min_shift, T - min_shift))),
                                                CROSS_LAGS, start)) for _ in range(n_shifts)]
        P[s, t] = (1 + np.sum(np.asarray(null) >= obs)) / (1 + n_shifts)
    return G, P


def screen_parents(Y, k=4):
    """{tgt: top-k sources} by bivariate (unconditioned) lagged-GC statistic."""
    Y = np.asarray(Y, float)
    n = len(Y)
    G, _ = lagged_gc_test(Y, conditioners={t: [] for t in range(n)}, parametric=True)
    return {t: [int(s) for s in np.argsort(-G[:, t]) if s != t][:k] for t in range(n)}
