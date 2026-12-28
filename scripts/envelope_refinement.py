"""Research-only envelope controls and one fixed candidate; no production hooks.

The candidate retains two count-table conditioner symbols: training-fitted
quadratic log-history predictions of conditional mean and variance. Its fitted
target null uses a quadratic log-history mean, external variance, ARCH(1), and
32-sample innovation blocks. It is approximate and must pass fresh calibration.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp
from scipy.signal import hilbert

from diagnose_joint_envelope_te import normalize
from conditional_te import lag_profiles

CONTROL_CASES = (
    "native_observed_common", "native_nonlinear_common", "native_variance_common",
    "native_quadratic_edge", "native_arch_null", "native_long_memory_null",
)
ALPHA_MEAN = 1.
ALPHA_VARIANCE = 10.
INNOVATION_BLOCK = 32


def quadratic_information(nodes=160):
    """Deterministic Gaussian quadrature for I(G; .8(G²−1)+.5 E), nats.

    E and G are independent N(0,1). Compare multiple node counts for convergence;
    exp and positive scaling of each channel preserve this scalar information.
    """
    locations, weights = np.polynomial.hermite.hermgauss(nodes)
    locations = locations * np.sqrt(2.)
    weights = weights / np.sqrt(np.pi)
    mean = .8 * (locations ** 2 - 1)
    observed = mean[:, None] + .5 * locations[None, :]
    density = logsumexp(np.log(weights)[None, None, :] - np.log(.5 * np.sqrt(2 * np.pi))
                        - .5 * ((observed[:, :, None] - mean[None, None, :]) / .5) ** 2, axis=-1)
    entropy = -np.sum(weights[:, None] * weights[None, :] * density)
    return float(entropy - .5 * np.log(2 * np.pi * np.e * .5 ** 2))


def control_fixture(case, seed, n_samples, lag=25):
    """Known envelope-domain controls; raw logs are observables, not latent HbO.

    log Z1 = .3(U+.15G), log Z2 = .3(U−.15G) so G is exactly observable.
    X[t−1] and Y[t] share G[t−25]. Conditioning on both log Z histories at
    lag 25 makes X→Y exactly null, including nonlinear/variance common causes.
    Oracle metadata is for diagnostic null sampling ONLY, never candidate fit.
    """
    rng = np.random.default_rng(seed)
    burn = 1000
    size = n_samples + burn
    noise = rng.normal(size=(7, size))
    logs = .3 * noise[:5].copy()
    truth = np.zeros((5, 5), dtype=bool)
    oracle_mean = np.zeros(size)
    oracle_sd = np.full(size, .15)
    if case in CONTROL_CASES[:3]:
        g, u = noise[5], noise[6]
        logs[2], logs[3] = .3 * (u + .15 * g), .3 * (u - .15 * g)
        driver_x, driver_y = g[1:size - lag + 1], g[:size - lag]
        if case == "native_nonlinear_common":
            driver_x, driver_y = driver_x ** 2 - 1, driver_y ** 2 - 1
        logs[0, lag:] = .3 * (.8 * driver_x + .5 * noise[0, lag:])
        if case == "native_variance_common":
            oracle_sd[lag:] = .15 * np.exp(.4 * driver_y)
        else:
            oracle_mean[lag:] = .24 * driver_y
        logs[1] = oracle_mean + oracle_sd * noise[1]
        expectation = "I(Y[t]; X[t-1] | Z1[t-25], Z2[t-25], other past) = 0"
    elif case == "native_quadratic_edge":
        logs[1, lag:] = .3 * (.8 * (noise[0, :-lag] ** 2 - 1) + .5 * noise[1, lag:])
        truth[0, 1] = True
        expectation = "Positive scalar TE; deterministic quadrature population reference"
    elif case in ("native_arch_null", "native_long_memory_null"):
        logs[:] = 0.
        innovations = np.zeros_like(logs)
        ar = .7 if case == "native_arch_null" else .98
        for t in range(1, size):
            sd = np.sqrt(.0225 + .6 * innovations[:, t - 1] ** 2) if case == "native_arch_null" else .15
            innovations[:, t] = sd * noise[:5, t]
            logs[:, t] = ar * logs[:, t - 1] + innovations[:, t]
        expectation = "All regions independent; all inter-region conditional transfers zero"
    else:
        raise ValueError(case)
    envelopes = np.exp(logs[:, burn:])
    metadata = {"case": case, "seed": seed, "lag_samples": lag,
                "truth_domain": "positive_envelopes_after_extraction", "expectation": expectation}
    oracle = {"mean": oracle_mean[burn:], "sd": oracle_sd[burn:]}
    return envelopes, truth, ~np.eye(5, dtype=bool), metadata, oracle


def raw_logs(data, native):
    return np.log(np.maximum(data if native else np.abs(hilbert(data, axis=1)), 1e-12))


def history_rows(logs, meta, src, tgt, u_max):
    tau, d = meta["embedding_delay"], meta["embedding_dimension"]
    t = np.arange(u_max + (d - 1) * tau, logs.shape[1])
    regions = [i for i in range(len(logs)) if i not in (src, tgt)]
    z = np.column_stack([logs[r, t - meta["history_lags"][r, tgt] - j * tau]
                         for r in regions for j in range(d)])
    return t, z


def polynomial_features(z, state=None):
    """Whiten ALL history directions before ridge; never truncate low variance.

    Per-column scaling alone leaves near-canceling common-cause directions very
    small and lets ridge erase them. Full-rank whitening fixes that mechanism.
    Its small singular-value floor is numerical regularization, not selection.
    """
    if state is None:
        mean, scale = z.mean(axis=0), np.maximum(z.std(axis=0), 1e-12)
        centered = (z - mean) / scale
        _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
        floor = max(float(singular.max()) * 1e-6, 1e-8)
        whitening = vectors.T * (np.sqrt(len(z)) / np.maximum(singular, floor))
    else:
        mean, scale = state["mean"], state["scale"]
        whitening = state["whitening"]
    a = ((z - mean) / scale) @ whitening
    expanded = np.column_stack([a, *(a[:, i] * a[:, j] for i in range(a.shape[1]) for j in range(i, a.shape[1]))])
    if state is None:
        f_mean, f_scale = expanded.mean(axis=0), np.maximum(expanded.std(axis=0), 1e-12)
        state = {"mean": mean, "scale": scale, "whitening": whitening,
                 "f_mean": f_mean, "f_scale": f_scale}
    return (expanded - state["f_mean"]) / state["f_scale"], state


def ridge(design, y, alpha):
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def fit_mean(logs, meta, src, tgt, u_max, feature_state=None):
    t, z = history_rows(logs, meta, src, tgt, u_max)
    features, state = polynomial_features(z, feature_state)
    exog = np.column_stack([np.ones(len(t)), features])
    order = int(meta["target_ar_orders"][tgt])
    while True:
        own = np.column_stack([logs[tgt, t - j] for j in range(1, order + 1)])
        design = np.column_stack([exog, own])
        coef = ridge(design, logs[tgt, t], ALPHA_MEAN)
        companion = np.zeros((order, order))
        companion[0] = coef[-order:]
        if order > 1:
            companion[1:, :-1] = np.eye(order - 1)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius < .995 or order == 1:
            break
        order -= 1
    if radius >= 1:
        raise ValueError("Unstable quadratic reduced mean model")
    residual = logs[tgt, t] - design @ coef
    residual -= residual.mean()
    residual *= np.sqrt(len(t) / max(1, len(t) - design.shape[1]))
    return {"t": t, "features": features, "state": state, "exog": exog,
            "coef": coef, "order": order, "radius": radius, "residual": residual}


def variance_fit(features, residual):
    exog = np.column_stack([np.ones(len(features)), features])
    epsilon = max(float(np.var(residual)) * 1e-4, 1e-12)
    coef = ridge(exog, np.log(residual ** 2 + epsilon), ALPHA_VARIANCE)
    log_variance = exog @ coef
    # This is a declared validity bound, not a silent numerical clipping rule.
    if np.max(np.abs(log_variance)) > 30:
        raise ValueError("External variance extrapolation exceeds validity bound")
    external_variance = np.exp(log_variance)
    smear = float(np.mean(residual ** 2 / external_variance))
    external_variance *= smear
    return coef, smear, external_variance


def predictive_conditioners(meta, training_logs, evaluation_logs, src, tgt, u_max):
    """Two jointly fitted nuisance scores; evaluation target never enters fitting."""
    fit = fit_mean(training_logs, meta, src, tgt, u_max)
    variance_coef, smear, _ = variance_fit(fit["features"], fit["residual"])
    t, z = history_rows(evaluation_logs, meta, src, tgt, u_max)
    features, _ = polynomial_features(z, fit["state"])
    train_scores = np.column_stack([fit["exog"] @ fit["coef"][:-fit["order"]],
                                    fit["exog"] @ variance_coef])
    scores = np.column_stack([np.column_stack([np.ones(len(t)), features]) @ fit["coef"][:-fit["order"]],
                             np.column_stack([np.ones(len(t)), features]) @ variance_coef])
    changed = dict(meta)
    changed["conditioner_symbols_per_pair"] = dict(meta["conditioner_symbols_per_pair"])
    conditioners = []
    span = (meta["embedding_dimension"] - 1) * meta["embedding_delay"]
    edges = []
    for j in range(2):
        bins = np.unique(np.quantile(train_scores[:, j], np.arange(1, meta["k0"]) / meta["k0"]))
        padded = np.zeros(len(meta["symbol_seqs"][tgt]), dtype=int)
        padded[t - span] = np.searchsorted(bins, scores[:, j], side="right")
        conditioners.append(padded)
        edges.append(bins)
    changed["conditioner_symbols_per_pair"][src, tgt] = conditioners
    state = {"feature_state": fit["state"], "mean_coef": fit["coef"], "mean_order": fit["order"],
             "variance_coef": variance_coef, "variance_smear": smear, "bins": edges}
    return changed, state


def adaptive_simulation(meta, evaluation_logs, src, tgt, u_max, n_surrogates, seed):
    """Fitted full-Z quadratic mean and variance/ARCH residual bootstrap."""
    fit = fit_mean(evaluation_logs, meta, src, tgt, u_max)
    _, _, variance = variance_fit(fit["features"], fit["residual"])
    w = fit["residual"] / np.sqrt(variance)
    omega, alpha = nnls(np.column_stack([np.ones(len(w) - 1), w[:-1] ** 2]), w[1:] ** 2)[0]
    if omega <= 1e-8 or alpha >= .98:
        raise ValueError("Unstable or degenerate ARCH conditional variance")
    innovation = w[1:] / np.sqrt(omega + alpha * w[:-1] ** 2)
    innovation -= innovation.mean()
    innovation /= max(float(innovation.std()), 1e-12)
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, len(innovation), (n_surrogates, int(np.ceil(len(fit["t"]) / INNOVATION_BLOCK))))
    index = (np.repeat(blocks, INNOVATION_BLOCK, axis=1)[:, :len(fit["t"])]
             + np.arange(len(fit["t"]))[None, :] % INNOVATION_BLOCK) % len(innovation)
    innovations = innovation[index]
    simulated = np.broadcast_to(evaluation_logs[tgt], (n_surrogates, evaluation_logs.shape[1])).copy()
    baseline = fit["exog"] @ fit["coef"][:-fit["order"]]
    past_w = np.zeros(n_surrogates)
    for j, t in enumerate(fit["t"]):
        mean = baseline[j] + simulated[:, t - np.arange(1, fit["order"] + 1)] @ fit["coef"][-fit["order"]:]
        current_w = np.sqrt(omega + alpha * past_w ** 2) * innovations[:, j]
        simulated[:, t] = mean + np.sqrt(variance[j]) * current_w
        past_w = current_w
    if not np.isfinite(simulated).all() or np.max(np.abs(simulated)) > 700:
        raise ValueError("Nonfinite adaptive target simulation")
    return simulated, {"order": fit["order"], "spectral_radius": fit["radius"],
                       "arch_omega": float(omega), "arch_alpha": float(alpha),
                       "innovation_block": INNOVATION_BLOCK,
                       "standardized_innovation_acf1": float(np.corrcoef(innovation[1:], innovation[:-1])[0, 1])}


def simulated_pair(meta, src, tgt, raw_log_targets, u_max):
    """Use the unchanged production count statistic/codebook on target draws."""
    amplitudes = normalize(np.exp(raw_log_targets))
    tau, d = meta["embedding_delay"], meta["embedding_dimension"]
    span = (d - 1) * tau
    vectors = np.stack([amplitudes[:, span - j * tau:amplitudes.shape[1] - j * tau] for j in range(d)], axis=-1)
    symbols = np.argmin(((vectors[:, :, None, :] - meta["codebook"][None, None, :, :]) ** 2).sum(axis=-1), axis=2)
    lag = int(meta["history_lags"][src, tgt])
    conditioners = meta["conditioner_symbols_per_pair"][src, tgt]
    observed = float(lag_profiles(meta["symbol_seqs"][src], meta["symbol_seqs"][tgt], conditioners,
                                  meta["k0"], [lag], "target", target_start=u_max)[0, 0])
    null = lag_profiles(meta["symbol_seqs"][src], symbols, conditioners, meta["k0"],
                        [lag], "target", target_start=u_max)[:, 0]
    if not np.isfinite(observed) or not np.isfinite(null).all():
        raise ValueError("Unsupported joint count table")
    return {"raw_te": observed, "ete": observed - float(null.mean()), "null_mean": float(null.mean()),
            "p_value": float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1)), "null_distribution": null}
