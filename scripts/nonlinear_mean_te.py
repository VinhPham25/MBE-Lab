"""Research candidate: add only a joint nonlinear conditioner mean to the null.

Production PCA/NG symbols, histories, fitted baseline AR coefficients and the
cube-root residual blocks stay fixed. No ARCH, new variance model, or fallback.
This fitted-model bootstrap still needs calibration after logic/smoke checks.
"""
from __future__ import annotations

import numpy as np

from diagnose_joint_envelope_te import digest, normalize
from envelope_refinement import history_rows, polynomial_features, raw_logs, simulated_pair

RIDGE_ALPHA = 1.


def _baseline_fit(meta, src, tgt, u_max):
    """Mirror the production reduced fit; parity is checked against its API."""
    logs = meta["log_envelopes"]
    t, z = history_rows(logs, meta, src, tgt, u_max)
    if len(t) < 100:
        raise ValueError("Insufficient reduced-model fit samples")
    exog = np.column_stack([np.ones(len(t)), z])
    order = int(meta["target_ar_orders"][tgt])
    while True:
        own = np.column_stack([logs[tgt, t - j] for j in range(1, order + 1)])
        design = np.column_stack([exog, own])
        coef = np.linalg.lstsq(design, logs[tgt, t], rcond=None)[0]
        ar = coef[-order:]
        companion = np.zeros((order, order))
        companion[0] = ar
        if order > 1:
            companion[1:, :-1] = np.eye(order - 1)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius < .999 or order == 1:
            break
        order -= 1
    if radius >= .999:
        raise ValueError("Unstable baseline reduced target model")
    residual = logs[tgt, t] - design @ coef
    residual -= residual.mean()
    rank = np.linalg.matrix_rank(design)
    return {"t": t, "z": z, "exog": exog, "design": design, "coef": coef,
            "ar": ar, "order": order, "spectral_radius": radius,
            "baseline_mean": design @ coef, "forcing": exog @ coef[:-order],
            "raw_residual": residual, "residual": residual * np.sqrt(len(t) / max(1, len(t) - rank)),
            "residual_df": float(len(t) - rank), "block_length": max(2, int(np.ceil(len(t) ** (1 / 3))))}


def _column_basis(design):
    u, _, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, :np.linalg.matrix_rank(design)]


def _correction_residual_df(baseline_design, features, alpha=RIDGE_ALPHA):
    """Residual df for S=P_B + H_Q(I−P_B), conditional on fixed designs.

    df = n−rank(B)−2 tr[H_Q(I−P_B)]+tr[H_Q²(I−P_B)]. The overlap matters
    because Q is projected off linear Z, not off baseline target AR columns.
    Computation uses feature-sized matrices, not an n-by-n smoother.
    """
    basis = _column_basis(baseline_design)
    gram = features.T @ features
    inverse = np.linalg.solve(gram + alpha * np.eye(features.shape[1]), np.eye(features.shape[1]))
    overlap = features.T @ basis
    overlap = overlap @ overlap.T
    tr_hr = np.trace(inverse @ gram) - np.trace(inverse @ overlap)
    tr_h2r = np.trace(inverse @ gram @ inverse @ gram) - np.trace(inverse @ gram @ inverse @ overlap)
    df = float(len(features) - basis.shape[1] - 2 * tr_hr + tr_h2r)
    if not np.isfinite(df) or df <= 1:
        raise ValueError("Insufficient residual degrees of freedom")
    return df


def fit_nonlinear_mean(meta, training_data, src, tgt, u_max, *, native_envelopes=False):
    """Fit a Z-only additive correction; keep baseline own-AR dynamics exact."""
    if not meta.get("history_training_independent", False):
        raise ValueError("Independent history training is required")
    training_data = np.asarray(training_data, dtype=float)
    if training_data.ndim != 2 or digest(training_data) != meta.get("history_training_sha256"):
        raise ValueError("Training data does not match the independent representation fit")
    logs = meta["log_envelopes"]
    if src == tgt or not (0 <= src < len(logs) and 0 <= tgt < len(logs)):
        raise ValueError("Distinct valid source and target indices required")
    training = training_data[meta["valid_indices"]]
    if not np.isfinite(training).all() or not np.isfinite(logs).all():
        raise ValueError("Finite aligned training/evaluation logs required")
    if native_envelopes and np.any(training <= 0):
        raise ValueError("Native envelopes must be strictly positive")
    training_logs = normalize(raw_logs(training, native_envelopes))
    if training_logs.shape == logs.shape and np.array_equal(training_logs, logs):
        raise ValueError("Training and evaluation windows must be independent")
    _, training_z = history_rows(training_logs, meta, src, tgt, u_max)
    if len(training_z) < 100:
        raise ValueError("Insufficient independent feature-training samples")
    _, feature_state = polynomial_features(training_z)
    baseline = _baseline_fit(meta, src, tgt, u_max)
    features, _ = polynomial_features(baseline["z"], feature_state)
    # Remove linear-Z components only. The correction remains a function of Z
    # and never changes the coefficients multiplying simulated target history.
    linear_z_basis = _column_basis(baseline["exog"])
    features = features - linear_z_basis @ (linear_z_basis.T @ features)
    coef = np.linalg.solve(features.T @ features + RIDGE_ALPHA * np.eye(features.shape[1]),
                           features.T @ baseline["raw_residual"])
    correction = features @ coef
    residual = logs[tgt, baseline["t"]] - baseline["baseline_mean"] - correction
    residual -= residual.mean()
    residual_df = _correction_residual_df(baseline["design"], features)
    result = dict(baseline)
    result.update(correction=correction, correction_coef=coef, feature_state=feature_state,
                  conditional_mean=baseline["baseline_mean"] + correction,
                  forcing=baseline["forcing"] + correction,
                  residual=residual * np.sqrt(len(residual) / residual_df), residual_df=residual_df)
    if not np.isfinite(result["residual"]).all() or not np.isfinite(result["forcing"]).all():
        raise ValueError("Nonfinite nonlinear conditional-mean fit")
    return result


def _simulate_fit(meta, fit, tgt, n_surrogates, seed):
    """Unchanged production residual-block sampling and fixed-AR recursion."""
    rng = np.random.default_rng(seed)
    t, block = fit["t"], fit["block_length"]
    blocks = rng.integers(0, len(t), (n_surrogates, int(np.ceil(len(t) / block))))
    index = (np.repeat(blocks, block, axis=1)[:, :len(t)] + np.arange(len(t))[None, :] % block) % len(t)
    innovations = fit["residual"][index]
    simulated = np.broadcast_to(meta["log_envelopes"][tgt],
                                (n_surrogates, meta["log_envelopes"].shape[1])).copy()
    for j, time in enumerate(t):
        simulated[:, time] = (fit["forcing"][j] + simulated[:, time - np.arange(1, fit["order"] + 1)]
                              @ fit["ar"] + innovations[:, j])
    raw = simulated * meta["log_envelope_std"][tgt] + meta["log_envelope_mean"][tgt]
    if not np.isfinite(raw).all() or np.max(np.abs(raw)) > 700:
        raise ValueError("Target simulation failed the finiteness/range guard")
    return raw


def compute_nonlinear_mean_pair(meta, training_data, src, tgt, ete_params, u_max, seed,
                                *, native_envelopes=False):
    """Experimental pair inference; no production dispatch or silent fallback."""
    n = int(ete_params.get("n_surrogates", 500))
    if n < 1:
        raise ValueError("At least one target draw is required")
    if ete_params.get("p_value_alternative", "greater") != "greater":
        raise ValueError("Only upper-tail TE tests are supported")
    if ete_params.get("floor_estimator", "mean") not in ("mean", "median"):
        raise ValueError("floor_estimator must be mean or median")
    fit = fit_nonlinear_mean(meta, training_data, src, tgt, u_max, native_envelopes=native_envelopes)
    draws = _simulate_fit(meta, fit, tgt, n, seed)
    result = simulated_pair(meta, src, tgt, draws, u_max)
    null = result["null_distribution"]
    floor = float(np.median(null)) if ete_params.get("floor_estimator") == "median" else float(null.mean())
    effect = result["raw_te"] - floor
    result.update(ete=max(0., effect) if ete_params.get("clip_negative", False) else effect,
                  valid=True, fallback=False, n_surrogates=n,
                  model={"candidate": "nonlinear_mean_only_v1", "ar_order": fit["order"],
                         "spectral_radius": fit["spectral_radius"], "block_length": fit["block_length"],
                         "residual_df": fit["residual_df"], "ridge_alpha": RIDGE_ALPHA,
                         "source_conditioner_paths_unchanged": True,
                         "conditioner_representation": "unchanged_production_pca",
                         "training_sha256": meta["history_training_sha256"]})
    return result
