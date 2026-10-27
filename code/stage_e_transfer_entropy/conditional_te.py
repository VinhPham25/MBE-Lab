"""Count-based conditional TE shared by observed and surrogate lag searches.

All retained conditioners stay in the table. Unsupported tables are unavailable,
never silently replaced by bivariate TE. Values are in nats.
"""
from __future__ import annotations

import numpy as np
from scipy.special import xlogy


MIN_SAMPLES_PER_CELL = 3


def quantize_pca_scores(projected, k0):
    """Fit equal-frequency bins separately to each retained PCA score axis.

    No original-space codebook is used. A single PC retains the historical 1-D
    return shape; multiple PCs return (time, component), not one joint symbol.
    """
    scores = np.asarray(projected, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all() or not scores.shape[0]:
        raise ValueError("PCA scores must be a nonempty finite 2-D matrix.")
    if k0 < 2:
        raise ValueError("The symbol alphabet must contain at least two states.")
    symbols = np.empty(scores.shape, dtype=int)
    for j in range(scores.shape[1]):
        axis = scores[:, j]
        # PCA signs are arbitrary. Canonicalizing before binning also handles
        # exact values on bin boundaries identically after a sign reversal.
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        edges = np.unique(np.quantile(axis, np.arange(1, k0) / k0))
        symbols[:, j] = np.searchsorted(edges, axis, side="right")
    return symbols[:, 0] if symbols.shape[1] == 1 else symbols


def _validated_symbols(source, target, conditioners, k0):
    if not isinstance(k0, (int, np.integer)) or k0 < 2:
        raise ValueError("The symbol alphabet must have at least two states.")
    source = np.asarray(source)
    target = np.asarray(target)
    conditioners = [np.asarray(z) for z in conditioners]
    if source.ndim == 1:
        source = source[None, :]
    if target.ndim == 1:
        target = target[None, :]
    if (source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]
            or (source.shape[0] != target.shape[0] and min(source.shape[0], target.shape[0]) != 1)):
        raise ValueError("Source and target symbols must have matching time axes.")
    for x in [source, target, *conditioners]:
        if (not np.isfinite(x).all() or np.any(x != np.floor(x))
                or np.any(x < 0) or np.any(x >= k0)):
            raise ValueError("Symbols must be finite integers in [0, k0).")
    if any(z.shape != (target.shape[1],) for z in conditioners):
        raise ValueError("All conditioners must match the target time axis.")
    return source.astype(int), target.astype(int), [z.astype(int) for z in conditioners]


def lag_profiles(source, target, conditioners, k0, lags, conditioner_alignment="source",
                 target_start=None):
    """Return TE for one or many source realizations over identical lag tests.

    Batching the source realizations makes a full surrogate maximum search
    practical without changing the frequency-count estimator. Each tested lag
    must have at least three observations per possible joint-table cell. This
    conservative, data-independent support rule is identical for real/null data.
    """
    source, target, conditioners = _validated_symbols(source, target, conditioners, k0)
    lags = np.asarray(list(lags), dtype=int)
    if not len(lags) or np.any(lags < 1):
        raise ValueError("At least one positive lag is required.")
    if conditioner_alignment not in ("source", "target"):
        raise ValueError("Conditioners must be source- or target-aligned.")
    n_batch = max(source.shape[0], target.shape[0])
    length = source.shape[1]
    source = np.broadcast_to(source, (n_batch, length))
    target = np.broadcast_to(target, (n_batch, length))
    # Compare lag candidates on the same target times and sample count. Otherwise
    # larger lags get a larger plug-in estimation bias merely from losing data.
    t_start = int(lags.max()) if target_start is None else int(target_start)
    if t_start < lags.max():
        raise ValueError("Target start cannot precede a requested history lag.")
    n_z_states = k0 ** len(conditioners)
    n_cells = k0 ** 3 * n_z_states
    output = np.full((n_batch, len(lags)), np.nan)
    min_count = MIN_SAMPLES_PER_CELL * n_cells
    for column, lag in enumerate(lags):
        n = length - t_start
        if n < min_count:
            continue
        z_index = np.zeros(n, dtype=int)
        for z in conditioners:
            z_values = z[t_start:] if conditioner_alignment == "target" else z[t_start-lag:length-lag]
            z_index = z_index * k0 + z_values
        for start in range(0, n_batch, 64):
            stop = min(start + 64, n_batch)
            base = ((target[start:stop, t_start:] * k0 + target[start:stop, t_start-1:-1])
                    * k0 * n_z_states + z_index)
            indices = base + source[start:stop, t_start - lag:length - lag] * n_z_states
            indices = indices + np.arange(stop - start)[:, None] * n_cells
            counts = np.bincount(indices.ravel(), minlength=(stop - start) * n_cells)
            counts = counts.reshape(stop - start, k0, k0, k0, n_z_states)
            def nlogn_sum(a):
                return xlogy(a, a).reshape(stop - start, -1).sum(axis=1)
            full_context = counts.sum(axis=1)
            reduced_joint = counts.sum(axis=3)
            reduced_context = reduced_joint.sum(axis=1)
            te = (nlogn_sum(counts) - nlogn_sum(full_context)
                  - nlogn_sum(reduced_joint) + nlogn_sum(reduced_context)) / n
            output[start:stop, column] = np.maximum(te, 0.0)
    return output


def at_lag(source, target, conditioners, u, k0, sparsity_threshold=0.95,
           conditioner_alignment="source"):
    """Single-lag API with explicit support diagnostics; no bivariate fallback."""
    source, target, conditioners = _validated_symbols(source, target, conditioners, k0)
    if not isinstance(u, (int, np.integer)) or u < 1:
        raise ValueError("A positive integer lag is required.")
    if source.shape[0] != 1 or target.shape[0] != 1:
        raise ValueError("The single-lag API expects one source realization.")
    target = target[0]
    n = max(0, len(target) - u)
    shape = (k0,) * (3 + len(conditioners))
    n_cells = k0 ** len(shape)
    supported = n >= MIN_SAMPLES_PER_CELL * n_cells
    meta = {"fallback": False, "valid": supported, "n_cells": n_cells,
            "table_shape": shape, "n_valid_samples": n,
            "sparsity_pct": float("nan"), "mean_count_occupied": float("nan"),
            "te_bivariate_fallback": None,
            "invalid_reason": None if supported else "insufficient_joint_table_samples"}
    if not supported:
        return float("nan"), meta
    samples = (target[u:], target[u - 1:-1], source[0, :n],
               *(z[u:] if conditioner_alignment == "target" else z[:n] for z in conditioners))
    indices = np.ravel_multi_index(samples, shape)
    counts = np.bincount(indices, minlength=n_cells)
    occupied = counts[counts > 0]
    meta["sparsity_pct"] = float(np.mean(counts == 0))
    meta["mean_count_occupied"] = float(occupied.mean())
    return float(lag_profiles(source, target, conditioners, k0, [u], conditioner_alignment)[0, 0]), meta
