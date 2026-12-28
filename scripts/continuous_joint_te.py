"""NG-free joint envelope CMI, with train-only histories/PCA and temporal exclusion.

Research estimator, not production significance. Conditional information is
estimated directly rather than subtracting separately estimated entropies.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from diagnose_joint_envelope_te import digest, normalize
from joint_history_te import select_history_lags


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


def prepare_continuous(data, training, config, amplitude_module, *, native=False):
    """Envelope extraction/embedding/history fitting; NEVER fits an NG codebook."""
    data, training = np.asarray(data, dtype=float), np.asarray(training, dtype=float)
    if data.ndim != 2 or training.ndim != 2 or data.shape[0] != training.shape[0]:
        raise ValueError("Matching ROI matrices required")
    if not np.isfinite(data).all() or not np.isfinite(training).all():
        raise ValueError("Continuous pilot requires all ROI values available")
    if np.shares_memory(data, training) or (data.shape == training.shape and np.array_equal(data, training)):
        raise ValueError("Independent training/evaluation windows required")
    core = amplitude_module._get_core()
    if native:
        if np.any(data <= 0) or np.any(training <= 0):
            raise ValueError("Native envelope inputs must be positive")
        amp, train_amp = normalize(data), normalize(training)
        taus = [core.compute_embedding_delay(row) for row in train_amp]
    else:
        amp, _ = amplitude_module.extract_amplitude_matrix(data, config)
        train_amp, taus = amplitude_module.extract_amplitude_matrix(training, config)
    cfg = config["stage_e_transfer_entropy"]["signal"]
    d, u_max, tau = int(cfg["embedding_dimension"]), int(cfg["u_max"]), int(min(taus))
    span = (d - 1) * tau
    lags, orders, _ = select_history_lags(
        train_amp, u_max, span,
        maximum_ar_order=int(cfg.get("history_ar_max_order", 8)))
    return {"amplitudes": amp, "training_amplitudes": train_amp,
            "vectors": [core.uniform_embed(row, d=d, tau=tau) for row in amp],
            "training_vectors": [core.uniform_embed(row, d=d, tau=tau) for row in train_amp],
            "history_lags": lags, "orders": orders, "tau": tau, "d": d, "span": span,
            "theiler": max(int(cfg.get("temporal_exclusion_min_samples", 25)),
                           2 * int(max(taus)), span), "u_max": u_max,
            "training_sha256": digest(training), "evaluation_sha256": digest(data)}


def pair_inputs(prepared, src, tgt, *, lags=None):
    lags = prepared["history_lags"] if lags is None else np.asarray(lags)
    vectors, train = prepared["vectors"], prepared["training_vectors"]
    t = np.arange(prepared["u_max"], len(vectors[0]))
    tr = np.arange(prepared["u_max"], len(train[0]))
    regions = [r for r in range(len(vectors)) if r not in (src, tgt)]
    z = np.hstack([vectors[r][t - lags[r, tgt]] for r in regions])
    zt = np.hstack([train[r][tr - lags[r, tgt]] for r in regions])
    # A target coordinate already present in Y_past adds no conditional info.
    # Removing it prevents a singular continuous density (common when tau=1).
    target_offsets = [-j * prepared["tau"] for j in range(prepared["d"])]
    past_offsets = [-1 - j * prepared["tau"] for j in range(prepared["d"])]
    keep = [j for j, offset in enumerate(target_offsets) if offset not in past_offsets]
    result = {"x": vectors[src][t - lags[src, tgt]], "xt": train[src][tr - lags[src, tgt]],
              "y": vectors[tgt][t][:, keep], "yt": train[tgt][tr][:, keep],
              "yp": vectors[tgt][t - 1], "ypt": train[tgt][tr - 1],
              "z": z, "zt": zt, "keep_target": keep, "t": t,
              "times": t + prepared["span"], "prepared": prepared, "source": src, "target": tgt}
    mean = zt.mean(axis=0)
    _, singular, loading = np.linalg.svd(zt - mean, full_matrices=False)
    for row in loading:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    rank = int(np.linalg.matrix_rank(zt - mean))
    if rank < 1:
        raise ValueError("Conditioner histories have no continuous rank")
    result["pca"] = {"mean": mean, "loading": loading[:rank],
                     "scale": np.maximum(singular[:rank] / np.sqrt(len(zt)), 1e-12), "rank": rank}
    return result


def estimator_inputs(pair, mode, *, target_envelope=None, scalar_future=False):
    """Fit scales/PCA only on training; rebuild both Y_now AND Y_past in nulls."""
    if mode not in ("full", "pca2", "pca3"):
        raise ValueError(mode)
    state = pair["pca"]
    number = state["rank"] if mode == "full" else int(mode[-1])
    if number > state["rank"]:
        raise ValueError("Requested PCA dimension unavailable")
    z = ((pair["z"] - state["mean"]) @ state["loading"][:number].T) / state["scale"][:number]
    y, yp = pair["y"], pair["yp"]
    if target_envelope is not None:
        p = pair["prepared"]
        row = np.asarray(target_envelope, dtype=float)
        if row.shape != (p["amplitudes"].shape[1],) or not np.isfinite(row).all() or np.any(row <= 0):
            raise ValueError("Finite positive surrogate target envelope required")
        row = normalize(row)
        vectors = np.column_stack([row[p["span"] - j * p["tau"]:len(row) - j * p["tau"]] for j in range(p["d"])])
        y, yp = vectors[pair["t"]][:, pair["keep_target"]], vectors[pair["t"] - 1]
    def scale(test, training):
        sd = training.std(axis=0)
        if np.any(sd <= 1e-12):
            raise ValueError("Constant continuous feature")
        return (test - training.mean(axis=0)) / sd
    x = scale(pair["x"], pair["xt"])
    y = scale(y, pair["yt"])
    yp = scale(yp, pair["ypt"])
    if scalar_future:
        y = y[:, :1]
    return x, y, np.column_stack([yp, z])


def separate_conditioning_counterexample():
    """An exact finite distribution: averaging/summing bivariate terms fails."""
    from itertools import product
    rows = np.array(list(product((0, 1), repeat=4)))
    a, b, c, own = rows.T
    x = y = a ^ b
    def entropy(*columns):
        _, counts = np.unique(np.column_stack(columns), axis=0, return_counts=True)
        p = counts / counts.sum()
        return float(-np.sum(p * np.log(p)))
    def cmi(conditioners):
        z = [own, *conditioners]
        return entropy(y, *z) + entropy(x, *z) - entropy(*z) - entropy(y, x, *z)
    single = [cmi([region]) for region in (a, b, c)]
    return {"joint_cmi_nats": cmi([a, b, c]), "individual_cmi_nats": single,
            "sum_nats": float(sum(single)), "average_nats": float(np.mean(single)),
            "explanation": "A and B jointly determine Y=X=A XOR B; each alone leaves apparent source information."}
