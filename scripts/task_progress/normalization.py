"""Duration-independent average pooling, shared by real and simulated trials."""
from __future__ import annotations

import numpy as np

TARGET_POINTS = 450
REFERENCE_INTERVALS = 1350
REFERENCE_SECONDS = 54.0


def average_trial(signals, target_points=TARGET_POINTS, *, sfreq=25.0):
    """Integrate piecewise-constant samples into equal-width progress bins.

    Each sample occupies [i, i+1). Fractional overlaps at bin boundaries
    preserve the full-trial mean, including when length is not divisible by
    target_points. Entirely NaN rows represent unavailable ROIs; partially
    missing or infinite rows are rejected. No labels enter this function.
    """
    x = np.asarray(signals, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("Expected a nonempty ROI-by-sample matrix")
    if isinstance(target_points, (bool, np.bool_)) or not isinstance(target_points, (int, np.integer)) or target_points < 2:
        raise ValueError("target_points must be an integer >= 2")
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("A positive original sampling rate is required")
    n = x.shape[1]
    if n < target_points:
        raise ValueError("Trial is shorter than target_points; upsampling is prohibited")
    missing = np.isnan(x).all(axis=1)
    if not np.isfinite(x[~missing]).all():
        raise ValueError("Available ROIs must contain only finite samples")
    boundaries = np.linspace(0.0, float(n), target_points + 1)
    left = np.minimum(np.floor(boundaries).astype(int), n - 1)
    fraction = boundaries - left
    values = x[~missing]
    cumulative = np.column_stack([np.zeros(len(values)), np.cumsum(values, axis=1)])
    integral = cumulative[:, left] + values[:, left] * fraction
    integral[:, -1] = cumulative[:, -1]
    pooled = np.full((len(x), target_points), np.nan)
    pooled[~missing] = np.diff(integral, axis=1) / np.diff(boundaries)
    return pooled, dict(
        original_samples=n, original_sfreq=float(sfreq),
        original_duration_s=(n - 1) / float(sfreq), target_points=int(target_points),
        samples_per_bin=n / target_points, sample_boundaries=boundaries.tolist(),
        progress_centers=((np.arange(target_points) + 0.5) / target_points).tolist(),
        missing_roi_mask=missing.tolist(),
        averaging="fractional_overlap_piecewise_constant", time_unit="fraction_of_trial",
    )


def matched_seconds(signals):
    """The original inclusive-endpoint 54-second control, at 25 Hz."""
    x = np.asarray(signals, dtype=float)
    if x.ndim != 2 or x.shape[1] < REFERENCE_INTERVALS + 1:
        raise ValueError("Trial has no complete 54-second control")
    return x[:, :REFERENCE_INTERVALS + 1].copy()


def strict_trial_mean(values):
    """Exactly two trials per retained edge; no successful-trial substitution."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("Exactly two trial vectors are required")
    out = np.full(x.shape[1], np.nan)
    valid = np.isfinite(x).all(axis=0)
    out[valid] = x[:, valid].mean(axis=0)
    return out
