"""Embedding, history choice and KSG conditional mutual information.

Verbatim copies, so this module does not load the older phase code. Sources:
compute_embedding_delay, uniform_embed   code/stage_e_transfer_entropy/phase_1/01_bivariate_dspte_core.py
_ar_order, select_history_lags           code/stage_e_transfer_entropy/joint_history_te.py
_matrix, ksg_cmi                         scripts/continuous_joint_te.py
mbe/tests/test_package.py checks that they still match.
"""
from __future__ import annotations
import logging
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
logger = logging.getLogger(__name__)

def compute_embedding_delay(
    x: np.ndarray,
    method: str = "autocorr_1_over_e",
) -> int:
    """
    The purpsoe of this method is to estimate the best time-delay embedding lag τ from the autocorrelation function.

    The normalized autocorrelation function (ACF) is a tool measuring the linear
    relationship between a time series and a version of itself shifted by a specific time lag τ.
    It's used to determine the optimal interval at which to sample the data to create independent coordinates, outputting
    a value from -1 to 1
    - 1: indicates perfect positive correlation where the signal is identical to its lagged version
    - 0: indicates no correlation (the values are independent of each other)
    - -1: indicates perfect negative correlation where the signal is identical to its lagged version but inverted

    The ACF is calculated by:
    R(τ) = E[(x(t)-μ)(x(t+τ)-μ)] / σ^2
    where μ is the mean of the time series and σ is the standard deviation of the time series.

    The embedding delay τ is the lag at which the normalised autocorrelation
    function (ACF) first drops to or below 1/e ≈ 0.368. This is the standard
    decorrelation time and is the recommended τ for phase-space reconstruction
    of fNIRS signals (see TRANSFER_ENTROPY_PROGRESS.md §Step 2).

    For a 25 Hz fNIRS signal after HRF deconvolution and 0.5 Hz low-pass
    filtering, observed τ values are typically 20–300 samples (0.8–12 s) —
    significantly longer than the "5–20 samples" cited in the PRD, which
    assumed the signal would behave like a narrowband oscillation. The Stage B
    preprocessing (LP at 0.5 Hz + GLM HRF deconvolution) produces signals
    with ACF that decays very slowly (r[1] ≈ 0.99 for most ROIs on A1).
    Validated on A1: τ ∈ {22, 39, 118, 164, 169} samples across 5 ROIs.
    Values outside [20, 300] are logged as a WARNING for review.

    Parameters
    ----------
    x : np.ndarray, shape (T,)
        1D time series. Should be mean-subtracted before ACF computation
        (done internally).
    method : str
        Delay estimation method. Currently only 'autocorr_1_over_e' is
        supported (lag at which normalised ACF first drops below 1/e).

    Returns
    -------
    tau : int
        Embedding delay in samples. Minimum value: 1 (returned if ACF
        never drops below 1/e within the valid lag range, or if the signal
        is constant / has zero variance).

    Notes
    -----
    ACF computation uses the full one-sided autocorrelation:
        r(k) = Σ_{t=0}^{T-k-1} (x[t] - μ)(x[t+k] - μ)
    normalised by r(0) so that r(0) = 1. This is the unbiased estimator
    (divides by T - k, not T) as implemented by np.correlate on zero-mean x.

    The 1/e threshold is used (not first zero-crossing) because fNIRS HbO
    signals often have a slow drift that prevents a clean zero crossing,
    while the 1/e point reliably marks the effective decorrelation time.
    """
    if method != "autocorr_1_over_e":
        raise ValueError(
            f"compute_embedding_delay: unsupported method '{method}'. "
            f"Only 'autocorr_1_over_e' is implemented."
        )

    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(
            f"compute_embedding_delay: expected 1D input, got shape {x.shape}"
        )

    T = len(x)
    if T < 4:
        logger.warning(
            "compute_embedding_delay: signal too short (T=%d), returning τ=1", T
        )
        return 1

    xc = x - x.mean() # zero-mean
    var = float(np.dot(xc, xc)) # variance of the time series

    if var == 0.0:
        logger.warning(
            "compute_embedding_delay: constant signal (zero variance), returning τ=1"
        )
        return 1

    # One-sided normalised ACF via np.correlate (full mode → 2T-1 values)
    # We take the second half [T-1 :] which is the positive-lag side.
    # Each lag-k value from np.correlate is Σ xc[t]*xc[t+k] (unnormalised).
    # Normalise by var (= ACF at lag 0) so ACF[0] = 1.
    full_corr = np.correlate(xc, xc, mode="full") # performs a sum of products by sliding one copy of xc across the other copy.
    # With a signal length of T, the full_corr will have a length of 2T-1.
    one_sided = full_corr[T - 1:] # Index T represents lag 0. Since we're only interested in how the signal correlates with its future 
    # self, we only take the positive lags (lags 0, 1, 2, ..., T-1) from the full_corr.
    acf = one_sided / var                       # normalised: acf[0] = 1.0

    threshold = 1.0 / np.e                      # ≈ 0.3679

    # Find first lag where ACF drops at or below threshold.
    # Search from lag=1 (lag=0 is always 1.0 by construction).
    tau = 1
    for k in range(1, T):
        if acf[k] <= threshold:
            tau = k
            break
    else:
        # ACF never drops below 1/e — use the lag of minimum ACF as fallback
        tau = int(np.argmin(acf[1:]) + 1)
        logger.warning(
            "compute_embedding_delay: ACF never dropped below 1/e (%.3f) "
            "within T=%d lags — using lag of minimum ACF as fallback: τ=%d",
            threshold, T, tau,
        )

    # Physiological range check: observed τ for ASTaUND HbO signals is 20–300
    # samples (0.8–12 s at 25 Hz). The 0.5 Hz LP filter + GLM HRF deconvolution
    # produces very slowly decorrelating signals (ACF r[1] ≈ 0.98–1.00).
    # Warn only if τ is suspiciously small (< 5) or extremely large (> 500).
    if tau < 5:
        logger.warning(
            "compute_embedding_delay: τ=%d samples is unusually small — "
            "signal may be white noise or an impulse.",
            tau,
        )
    elif tau > 500:
        logger.warning(
            "compute_embedding_delay: τ=%d samples is unusually large — "
            "signal may be near-constant or have a very slow trend.",
            tau,
        )
    else:
        logger.debug("compute_embedding_delay: τ=%d samples (ACF 1/e threshold)", tau)

    return tau


def uniform_embed(theta: np.ndarray, d: int, tau: int) -> np.ndarray:
    """
    Reconstruct the phase-space trajectory via uniform time-delay embedding
    (Wang 2020 Eq. 10).

    Each row of the output is a delay-coordinate vector:

        row i = [θ(i+(d-1)τ),  θ(i+(d-2)τ),  ...,  θ(i+τ),  θ(i)]

    Written with the *most recent* sample first, so row 0 corresponds to
    the earliest time at which a full d-dimensional history is available:
    t = (d-1)·τ.  Equivalently, in the notation of the paper:

        θ_t^{xd} = [θ_x(t),  θ_x(t-τ),  ...,  θ_x(t-(d-1)τ)]

    where t starts at (d-1)·τ (the first valid sample) and runs to T-1.

    Parameters
    ----------
    theta : np.ndarray, shape (T,)
        1D phase (or amplitude) time series.  Can also be used on raw
        amplitude sequences for Phase 3 embedding.
    d : int
        Embedding dimension.  d=1 returns the original series reshaped as
        a column vector.  d=3 is the default for dSPTE (configurable).
    tau : int
        Embedding delay in samples (≥ 1).  Must satisfy
        (d-1)*tau < T, otherwise no valid rows exist.

    Returns
    -------
    embedded : np.ndarray, shape (T - (d-1)*tau, d)
        Each row is one delay-coordinate vector.  The number of valid rows
        is T - (d-1)*tau (no NaN padding — only rows with a full history
        are included, per the spec).

    Raises
    ------
    ValueError
        If theta is not 1D, d < 1, tau < 1, or the signal is too short
        to produce at least one valid embedding row.

    Notes
    -----
    **Column layout:** column 0 = θ(t)  (most recent),
    column j = θ(t - j·τ)  (j steps back).  This matches Wang (2020)'s
    convention where the current sample is listed first.

    **Efficiency:** implemented via stride-tricks on a pre-allocated index
    array — O(T·d) time, no Python loop over rows.  For the ASTaUND window
    size (T=1351, d=3, τ≈100) the embedded matrix has shape (1151, 3) and
    fits easily in memory.

    **Embedding span:** the total time history captured per row is
    (d-1)·τ samples.  With d=3 and τ=100 (typical for ASTaUND HbO phase),
    each row spans 200 samples = 8 s — covering the full hemodynamic
    response peak.
    """
    theta = np.asarray(theta, dtype=float)

    if theta.ndim != 1:
        raise ValueError(
            f"uniform_embed: expected 1D input, got shape {theta.shape}"
        )
    if d < 1:
        raise ValueError(f"uniform_embed: d must be ≥ 1, got {d}")
    if tau < 1:
        raise ValueError(f"uniform_embed: tau must be ≥ 1, got {tau}")

    T = len(theta)
    history = (d - 1) * tau          # samples of history required per row
    n_rows = T - history             # number of valid embedding rows

    if n_rows < 1:
        raise ValueError(
            f"uniform_embed: signal too short for embedding. "
            f"T={T}, d={d}, tau={tau} → need T > (d-1)*tau = {history}, "
            f"but only {n_rows} valid rows would result."
        )

    # Build index matrix: shape (n_rows, d)
    # row_starts[i] = index of the most-recent sample for row i = i + history
    # col j gives the index of the j-th lag: row_start - j*tau
    row_starts = np.arange(history, T)           # shape (n_rows,)  = i + history
    lags = np.arange(d) * tau                    # shape (d,)       = [0, τ, 2τ, ...]
    indices = row_starts[:, np.newaxis] - lags   # shape (n_rows, d)

    embedded = theta[indices]                    # shape (n_rows, d)

    logger.debug(
        "uniform_embed: T=%d  d=%d  tau=%d  → shape %s  "
        "(history span: %d samples = %.2f s @ 25 Hz)",
        T, d, tau, embedded.shape, history, history / 25.0,
    )
    return embedded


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


def _matrix(a, n=None):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not np.isfinite(a).all() or (n is not None and len(a) != n):
        raise ValueError("Finite two-dimensional arrays with matching rows required")
    return a


def ksg_cmi(x, y, context, *, k=4, theiler=0, times=None, seed=0):
    """Frenzel–Pompe/KSG conditional MI, Chebyshev metric, natural-log units.

    Self and |time_i−time_j|≤theiler neighbors are excluded in EVERY space.
    Strict-radius counts omit self, so digamma(count+1) matches the standard
    self-inclusive convention. Negative finite-sample estimates are retained.
    """
    x, y = _matrix(x), _matrix(y)
    z = _matrix(context, len(x))
    if len(y) != len(x) or not x.shape[1] or not y.shape[1]:
        raise ValueError("Source and target require nonempty matching features")
    n = len(x)
    if not isinstance(k, (int, np.integer)) or k < 1 or not isinstance(theiler, (int, np.integer)) or theiler < 0:
        raise ValueError("k must be positive and temporal exclusion nonnegative")
    t = np.arange(n) if times is None else np.asarray(times)
    if t.shape != (n,) or not np.isfinite(t).all() or np.any(t != np.floor(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Unique increasing integer sample times required")
    excluded = np.searchsorted(t, t + theiler, side="right") - np.searchsorted(t, t - theiler, side="left")
    eligible = n - excluded
    if n < 2 or int(eligible.min()) < k:
        raise ValueError("Insufficient eligible neighbors after temporal exclusion")
    rng = np.random.default_rng(seed)
    x = x + rng.normal(0, 1e-8, x.shape)
    y = y + rng.normal(0, 1e-8, y.shape)
    z = z + rng.normal(0, 1e-8, z.shape)
    joint = np.column_stack([x, y, z])
    count = min(n, k + 2 * theiler + 1)
    distances, neighbors = cKDTree(joint).query(joint, k=count, p=np.inf, workers=1)
    allowed = np.abs(t[neighbors] - t[:, None]) > theiler
    epsilon = np.partition(np.where(allowed, distances, np.inf), k - 1, axis=1)[:, k - 1]
    if not np.isfinite(epsilon).all() or np.any(epsilon <= 0):
        raise ValueError("Degenerate nearest-neighbor radii")
    radius = np.nextafter(epsilon, 0)
    # Unique integer timestamps imply excluded points are also inside this
    # index band, even when sample times have gaps.
    width = min(theiler, n - 1)
    indices = np.arange(n)[:, None] + np.arange(-width, width + 1)[None, :]
    valid = (indices >= 0) & (indices < n)
    indices = np.clip(indices, 0, n - 1)
    temporal = valid & (np.abs(t[indices] - t[:, None]) <= theiler)

    def counts(points):
        if not points.shape[1]:
            return eligible
        all_counts = cKDTree(points).query_ball_point(points, radius, p=np.inf, return_length=True, workers=1)
        distance = np.max(np.abs(points[indices] - points[:, None, :]), axis=2)
        blocked = np.sum(temporal & (distance <= radius[:, None]), axis=1)
        return all_counts - blocked

    nz = counts(z)
    nxz, nyz = counts(np.column_stack([x, z])), counts(np.column_stack([y, z]))
    value = float(digamma(k) + np.mean(digamma(nz + 1) - digamma(nxz + 1) - digamma(nyz + 1)))
    return {"cmi_nats": value, "n_samples": n, "k": int(k), "theiler_samples": int(theiler),
            "min_eligible_neighbors": int(eligible.min()), "joint_dimension": joint.shape[1],
            "median_neighbor_radius": float(np.median(epsilon))}

