"""Frozen, paired diagnostics for joint envelope TE; never changes production settings.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python
scripts/diagnose_joint_envelope_te.py --output data/simulated/te_diagnostic_phase
Results are pair diagnostics, not network decisions or a new calibration cohort.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.signal import hilbert
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
import yaml

from validate_te_baseline import LAG, ROI_NAMES, make_fixture, rejection_mask, score
from validate_te_toy import ROOT, TE, json_safe, load_module

sys.path.insert(0, str(TE))
from conditional_te import lag_profiles
from joint_history_te import _pca_fit_apply, target_bootstrap_pair

CASES = (
    "independent_white", "independent_ar", "independent_slow_ar", "one_edge",
    "common_driver", "chain", "nonlinear_one_edge", "pca_common_driver",
    "envelope_modulated_edge", "native_envelope_edge", "native_envelope_null",
)
PAIRS = {
    "common_driver": [(0, 1), (0, 2), (1, 2)],
    "chain": [(0, 1), (1, 2), (0, 2)],
    "pca_common_driver": [(0, 1), (1, 0)],
}
PRODUCTION = [
    ROOT / "config.yaml", TE / "joint_history_te.py", TE / "conditional_te.py",
    TE / "11_symbolic_ete_core.py", TE / "phase_4/14_amplitude_dste.py",
    TE / "utils_te.py", TE / "phase_1/01_bivariate_dspte_core.py",
    TE / "phase_2/06_multivariate_dspte.py", ROOT / "code/utils.py",
]


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_hashes(paths):
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def normalize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-12)


def native_fixture(seed, n_samples, edge=True):
    """Positive envelopes AFTER extraction, exp of an iid Gaussian lagged channel.

    Invertibility of exp preserves finite-history conditional MI. Y[t] has no
    autocorrelation and all three other regions are independent. At lag 25,
    I(Y[t]; X[t-25] | Y_past, Z_past) = .5 log(1 + (.8/.5)^2), or zero.
    This is an estimator/null control, NOT an HbO or Hilbert reconstruction test.
    """
    logs = np.random.default_rng(seed).normal(0, .3, (5, n_samples + LAG))
    logs[1, LAG:] = .5 * logs[1, LAG:] + (.8 * logs[0, :-LAG] if edge else 0)
    envelopes = np.exp(logs[:, LAG:])
    truth = np.zeros((5, 5), dtype=bool)
    truth[0, 1] = edge
    return envelopes, truth, ~np.eye(5, dtype=bool), {
        "case": "native_envelope_edge" if edge else "native_envelope_null",
        "seed": seed, "lag_samples": LAG,
        "population_scalar_te_nats": float(.5 * np.log1p((.8 / .5) ** 2)) if edge else 0.,
        "truth_domain": "post_extraction_positive_envelopes",
    }


def fixture(case, seed, n_samples):
    if case.startswith("native_envelope_"):
        return native_fixture(seed, n_samples, case.endswith("edge"))
    return make_fixture(case, seed, n_samples)


def native_module(p4):
    def extract(data, config=None):
        amp = normalize(np.asarray(data))
        return amp, [p4._get_core().compute_embedding_delay(row) for row in amp]
    return SimpleNamespace(
        extract_amplitude_matrix=extract,
        symbolise_multivariate_amplitude=p4.symbolise_multivariate_amplitude,
        _get_core=p4._get_core, _get_utils_te=p4._get_utils_te,
    )


def prepare(case, train, evaluation, config, p4):
    from joint_history_te import compute_aligned_matrix
    module = native_module(p4) if case.startswith("native_envelope_") else p4
    raw, delays, meta = compute_aligned_matrix(evaluation, config, ROI_NAMES, train, module)
    if case.startswith("native_envelope_"):
        logs = np.log(evaluation)
        meta.update(log_envelopes=normalize(logs), log_envelope_mean=logs.mean(axis=1),
                    log_envelope_std=logs.std(axis=1))
    train_amp, _ = module.extract_amplitude_matrix(train, config)
    embed = p4._get_core().uniform_embed
    tau, d = meta["embedding_delay"], meta["embedding_dimension"]
    train_vectors = [embed(a, d=d, tau=tau) for a in train_amp]
    test_vectors = [embed(a, d=d, tau=tau) for a in meta["amplitudes"]]
    return meta, train_vectors, test_vectors


def reference_lags(case, learned):
    """Generating-time control, not an oracle for transformed conditional graphs."""
    lags = np.full_like(learned, LAG)
    np.fill_diagonal(lags, 0)
    if case == "chain":
        lags[0, 2] = 2 * LAG
    return lags


def pair_view(meta, train_vectors, test_vectors, src, tgt, lags, u_max):
    """Re-fit PCA on training histories at the requested lags, on identical rows."""
    conditioners = [r for r in range(len(test_vectors)) if r not in (src, tgt)]
    train_t = np.arange(u_max, len(train_vectors[0]))
    t = np.arange(u_max, len(test_vectors[0]))
    z_train = np.hstack([train_vectors[r][train_t - lags[r, tgt]] for r in conditioners])
    z = np.hstack([test_vectors[r][t - lags[r, tgt]] for r in conditioners])
    n_pc = len(meta["conditioner_symbols_per_pair"][src, tgt])
    symbols, pca = _pca_fit_apply(z_train, z, n_pc, meta["k0"])
    scores_train = (z_train - pca["feature_mean"]) @ pca["feature_loadings"].T
    scores = (z - pca["feature_mean"]) @ pca["feature_loadings"].T
    padded = []
    for s in symbols:
        a = np.zeros(len(test_vectors[0]), dtype=int)
        a[t] = s
        padded.append(a)
    changed = dict(meta)
    changed["history_lags"] = lags.copy()
    changed["conditioner_symbols_per_pair"] = dict(meta["conditioner_symbols_per_pair"])
    changed["conditioner_symbols_per_pair"][src, tgt] = padded
    arrays = {
        "x_train": train_vectors[src][train_t - lags[src, tgt]],
        "x": test_vectors[src][t - lags[src, tgt]],
        "y_train": train_vectors[tgt][train_t], "y": test_vectors[tgt][t],
        "yp_train": train_vectors[tgt][train_t - 1], "yp": test_vectors[tgt][t - 1],
        "z_train": z_train, "z": z, "scores_train": scores_train, "scores": scores,
        "symbols": np.column_stack(symbols), "train_t": train_t, "t": t,
    }
    return changed, arrays, pca


class ContinuousReference:
    def __init__(self):
        self.error = None
        try:
            sys.path.insert(0, str(ROOT / "IDTxl"))
            from idtxl.estimators_python import PythonKraskovCMI
            self.estimator = PythonKraskovCMI
        except ImportError as exc:
            self.estimator = None
            self.error = str(exc)

    def estimate(self, x, y, z, train_x=None, train_y=None, train_z=None, seed=0):
        if self.estimator is None:
            return None
        def scaled(a, training):
            training = a if training is None else training
            return (a - training.mean(axis=0)) / np.maximum(training.std(axis=0), 1e-12)
        estimator = self.estimator({"kraskov_k": 4, "normalise": False,
                                    "rng_seed": seed, "num_threads": 1})
        return float(estimator.estimate(var1=scaled(x, train_x), var2=scaled(y, train_y),
                                        conditional=scaled(z, train_z)))

    def matched(self, arrays, seed):
        result = {}
        for name, z, train_z in (
            ("continuous_pca", arrays["scores"], arrays["scores_train"]),
            ("continuous_full", arrays["z"], arrays["z_train"]),
        ):
            context = np.column_stack([arrays["yp"], z])
            training = np.column_stack([arrays["yp_train"], train_z])
            result[name + "_cmi_nats"] = self.estimate(
                arrays["x"], arrays["y"], context, arrays["x_train"],
                arrays["y_train"], training, seed)
        return result


def reduced_fit(meta, src, tgt, u_max):
    """Reproduce production nuisance fit; used only to inspect its adequacy."""
    logs = meta["log_envelopes"]
    tau, d = meta["embedding_delay"], meta["embedding_dimension"]
    t = np.arange((d - 1) * tau + u_max, logs.shape[1])
    conditioners = [r for r in range(len(logs)) if r not in (src, tgt)]
    exog = np.column_stack([np.ones(len(t)), *(
        logs[r, t - meta["history_lags"][r, tgt] - j * tau]
        for r in conditioners for j in range(d))])
    order = int(meta["target_ar_orders"][tgt])
    while True:
        own = np.column_stack([logs[tgt, t - j] for j in range(1, order + 1)])
        design = np.column_stack([exog, own])
        coef = np.linalg.lstsq(design, logs[tgt, t], rcond=None)[0]
        companion = np.zeros((order, order))
        companion[0] = coef[-order:]
        if order > 1:
            companion[1:, :-1] = np.eye(order - 1)
        radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if radius < .995 or order == 1:
            break
        order -= 1
    if radius >= 1:
        raise ValueError("Unstable reduced model")
    residual = logs[tgt, t] - design @ coef
    residual -= residual.mean()
    residual *= np.sqrt(len(t) / max(1, len(t) - np.linalg.matrix_rank(design)))
    return {"t": t, "design": design, "exog": exog, "coef": coef,
            "order": order, "radius": radius, "residual": residual,
            "block_length": max(2, int(np.ceil(len(t) ** (1 / 3))))}


def simulate_reduced(meta, tgt, fit, n_surrogates, seed):
    """Same seed and recursion as production; tests compare the resulting TE null."""
    rng = np.random.default_rng(seed)
    t, residual, order = fit["t"], fit["residual"], fit["order"]
    block = fit["block_length"]
    blocks = rng.integers(0, len(t), (n_surrogates, int(np.ceil(len(t) / block))))
    indices = (np.repeat(blocks, block, axis=1)[:, :len(t)] + np.arange(len(t))[None, :] % block) % len(t)
    simulated = np.broadcast_to(meta["log_envelopes"][tgt],
                                (n_surrogates, meta["log_envelopes"].shape[1])).copy()
    baseline = fit["exog"] @ fit["coef"][:-order]
    for j, current in enumerate(t):
        simulated[:, current] = (baseline[j] + simulated[:, current - np.arange(1, order + 1)]
                                  @ fit["coef"][-order:] + residual[indices[:, j]])
    return simulated


def acf(values, lag):
    values = np.atleast_2d(values)
    a, b = values[:, lag:], values[:, :-lag]
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.maximum(np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)), 1e-12)


def null_diagnostics(meta, src, tgt, u_max, seed, n_surrogates=100):
    fit = reduced_fit(meta, src, tgt, u_max)
    residual, t = fit["residual"], fit["t"]
    simulated = simulate_reduced(meta, tgt, fit, n_surrogates, seed)
    observed = meta["log_envelopes"][tgt, t]
    generated = simulated[:, t]
    summaries = {}
    for name, observed_stat, surrogate_stats in (
        ("target_log_acf_1", acf(observed, 1)[0], acf(generated, 1)),
        ("target_log_acf_25", acf(observed, 25)[0], acf(generated, 25)),
        ("target_log_variance", np.var(observed), np.var(generated, axis=1)),
    ):
        lower, upper = np.quantile(surrogate_stats, [.025, .975])
        summaries[name] = {"observed": float(observed_stat), "bootstrap_95_interval": [float(lower), float(upper)],
                           "outside_interval": bool(observed_stat < lower or observed_stat > upper)}
    def correlation(a, b):
        a = np.atleast_2d(a)
        b = b - b.mean()
        a = a - a.mean(axis=1, keepdims=True)
        return (a * b).sum(axis=1) / np.maximum(np.sqrt((a * a).sum(axis=1) * (b * b).sum()), 1e-12)
    for region in range(len(meta["log_envelopes"])):
        if region in (src, tgt):
            continue
        z = meta["log_envelopes"][region, t - meta["history_lags"][region, tgt]]
        for label, predictor in (("linear", z), ("squared", z ** 2)):
            observed_stat = correlation(observed, predictor)[0]
            lower, upper = np.quantile(correlation(generated, predictor), [.025, .975])
            summaries[f"target_log_Z{region}_{label}_correlation"] = {
                "observed": float(observed_stat), "bootstrap_95_interval": [float(lower), float(upper)],
                "outside_interval": bool(observed_stat < lower or observed_stat > upper)}
    # Under the fitted null, residual heteroskedasticity and long dependence are
    # not explicitly modeled. These p-values flag misspecification, not edges.
    lb = acorr_ljungbox(residual, lags=[10, 25, 50], return_df=True)
    return {
        "order": fit["order"], "spectral_radius": fit["radius"], "block_length": fit["block_length"],
        "residual_acf_1": float(acf(residual, 1)[0]),
        "residual_acf_25": float(acf(residual, 25)[0]),
        "squared_residual_acf_1": float(acf(residual ** 2, 1)[0]),
        "ljung_box_p": {str(lag): float(lb.loc[lag, "lb_pvalue"]) for lag in (10, 25, 50)},
        "breusch_pagan_p": float(het_breuschpagan(residual, fit["design"])[1]),
        "reduced_in_sample_r2": float(1 - np.var(residual) / np.var(observed)),
        "bootstrap_checks": summaries,
    }


def prediction_r2(train_x, train_y, test_x, test_y, quadratic=False):
    """Fixed train-only ridge probe; poor R2 is not proof of absent information."""
    def expand(a):
        if not quadratic:
            return a
        return np.column_stack([a, *(a[:, i] * a[:, j] for i in range(a.shape[1]) for j in range(i, a.shape[1]))])
    a, b = expand(train_x), expand(test_x)
    mean, sd = a.mean(axis=0), np.maximum(a.std(axis=0), 1e-12)
    a = np.column_stack([np.ones(len(a)), (a - mean) / sd])
    b = np.column_stack([np.ones(len(b)), (b - mean) / sd])
    penalty = np.eye(a.shape[1])
    penalty[0, 0] = 0
    coef = np.linalg.solve(a.T @ a + penalty, a.T @ train_y)
    return float(1 - np.sum((test_y - b @ coef) ** 2) / np.sum((test_y - test_y.mean()) ** 2))


def driver_recovery(train, evaluation, arrays, meta):
    # Z1 - Z2 = .3 G in this fixture, before the noninvertible magnitude map.
    train_g, test_g = (train[2] - train[3]) / .3, (evaluation[2] - evaluation[3]) / .3
    span = (meta["embedding_dimension"] - 1) * meta["embedding_delay"]
    train_t, t = arrays["train_t"] + span - LAG, arrays["t"] + span - LAG
    signed_train = train[[2, 3]][:, train_t].T
    signed_test = evaluation[[2, 3]][:, t].T
    target_train, target = np.abs(hilbert(train_g))[train_t], np.abs(hilbert(test_g))[t]
    # Quantizer edges are fitted on training PCA scores; make categorical basis.
    edges = [np.unique(np.quantile(arrays["scores_train"][:, j], np.arange(1, meta["k0"]) / meta["k0"]))
             for j in range(arrays["scores_train"].shape[1])]
    train_symbols = np.column_stack([np.searchsorted(e, arrays["scores_train"][:, j], side="right") for j, e in enumerate(edges)])
    def onehot(symbols):
        labels = sum(symbols[:, j] * meta["k0"] ** j for j in range(symbols.shape[1]))
        return np.eye(meta["k0"] ** symbols.shape[1])[labels]
    results = {"signed_driver_from_signed_Z_linear_r2": prediction_r2(
        signed_train, train_g[train_t], signed_test, test_g[t])}
    for name, a, b in (("envelope_full", arrays["z_train"], arrays["z"]),
                       ("envelope_pca", arrays["scores_train"], arrays["scores"]),
                       ("envelope_symbols", onehot(train_symbols), onehot(arrays["symbols"]))):
        results[name + "_driver_envelope_linear_r2"] = prediction_r2(a, target_train, b, target)
        if name != "envelope_symbols":
            results[name + "_driver_envelope_quadratic_r2"] = prediction_r2(a, target_train, b, target, True)
    return results


def summarize(records):
    groups = {}
    for row in records:
        key = (row["case"], row["regime"], row["source"], row["target"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for (case, regime, src, tgt), rows in groups.items():
        available = [r for r in rows if r["available"]]
        numeric = ["source_lag_samples", "structural_lag_error_samples", "raw_te_nats", "ete_nats",
                   "continuous_pca_cmi_nats", "continuous_full_cmi_nats", "scalar_log_cmi_nats"]
        medians = {k: float(np.median([r[k] for r in available if r.get(k) is not None]))
                   for k in numeric if any(r.get(k) is not None for r in available)}
        summaries.append({"case": case, "regime": regime, "source": src, "target": tgt,
                          "n": len(rows), "available": len(available),
                          "pair_p_le_05": sum(r["p_value"] <= .05 for r in available),
                          "pair_p_le_0025": sum(r["p_value"] <= .0025 for r in available),
                          "median": medians})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--realizations", type=int, default=20)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--n-surrogates", type=int, default=500)
    args = parser.parse_args()
    if args.realizations < 1 or args.n_surrogates < 1:
        parser.error("realizations and n-surrogates must be positive")
    seeds = list(range(args.seed_start, args.seed_start + args.realizations))
    if any(3000 <= seed <= 3299 for seed in seeds):
        parser.error("completed held-out seeds 3000–3299 are excluded")
    args.output.mkdir(parents=True, exist_ok=False)
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(ROOT / "code"))
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    params = copy.deepcopy(config["stage_e_transfer_entropy"]["phase_4"]["ete"])
    params["n_surrogates"] = args.n_surrogates
    frozen = file_hashes(PRODUCTION)
    protocol = {
        "version": "joint_envelope_diagnostics_v1", "seeds": seeds,
        "training_seed_rule": "100000 + evaluation_seed", "n_samples_per_window": 1351,
        "cases": args.cases, "regimes": ["learned", "generating_lag_control"],
        "n_surrogates": args.n_surrogates, "n_bootstrap_adequacy_draws": 100,
        "production_sha256": frozen,
        "diagnostic_sha256": file_hashes([Path(__file__).resolve(), ROOT / "scripts/envelope_fixture.py", ROOT / "scripts/validate_te_baseline.py"]),
        "scope": "No tuning; pair diagnostics plus full BH alpha=.05 linear-graph regression controls; no null calibration certification.",
        "linear_network_cases": ["one_edge", "common_driver", "chain"],
        "continuous": "PythonKraskovCMI k=4, train-scaled, 1e-8 jitter, seed fixed; no Theiler exclusion; descriptive, no continuous p-values.",
        "lag_control": "Generating lags are diagnostic labels; not known envelope conditional graphs.",
        "native_control": "Post-Hilbert positive envelopes bypass extraction; analytic scalar log-Gaussian TE.",
        "driver_probe": "Train-only ridge alpha=1; fixed linear/quadratic/categorical probes; no tuning.",
    }
    (args.output / "PROTOCOL.json").write_text(json.dumps(json_safe(protocol), indent=2) + "\n")
    p4 = load_module("diagnostic_p4", TE / "phase_4/14_amplitude_dste.py")
    reference = ContinuousReference()
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "python_ksg_available": reference.estimator is not None, "python_ksg_error": reference.error,
               "jpype_available": importlib.util.find_spec("jpype") is not None}
    records, fixtures, networks = [], [], []
    started = time.monotonic()
    with (args.output / "pairs.jsonl").open("w") as stream:
        for case in args.cases:
            pairs = PAIRS.get(case, [(0, 1)] if case.startswith("independent_") else [(0, 1), (1, 0)])
            for seed in seeds:
                evaluation, truth, assessed, fixture_meta = fixture(case, seed, 1351)
                train = fixture(case, 100000 + seed, 1351)[0]
                meta, train_vectors, test_vectors = prepare(case, train, evaluation, config, p4)
                fixtures.append({"case": case, "seed": seed, "evaluation_sha256": digest(evaluation),
                                 "training_sha256": digest(train), "metadata": fixture_meta,
                                 "embedding_delay": meta["embedding_delay"], "k0": meta["k0"]})
                learned_p = np.full((5, 5), np.nan)
                for regime in protocol["regimes"]:
                    lags = meta["history_lags"] if regime == "learned" else reference_lags(case, meta["history_lags"])
                    for src, tgt in pairs:
                        null_seed = 900000 + seed * 100 + src * 5 + tgt
                        has_delay_reference = bool(truth[src, tgt] or (case == "chain" and (src, tgt) == (0, 2)))
                        row = {"case": case, "seed": seed, "regime": regime, "source": src, "target": tgt,
                               "source_lag_samples": int(lags[src, tgt]), "n_samples": len(test_vectors[0]) - u_max,
                               "structural_lag_error_samples": (abs(int(lags[src, tgt]) - int(reference_lags(case, lags)[src, tgt]))
                                                                if has_delay_reference else None),
                               "generating_link": bool(truth[src, tgt]),
                               "conditioner_lags": {str(r): int(lags[r, tgt]) for r in range(5) if r not in (src, tgt)},
                               "available": False}
                        view, arrays, pca = pair_view(meta, train_vectors, test_vectors, src, tgt, lags, u_max)
                        if regime == "learned":
                            for actual, rebuilt in zip(meta["conditioner_symbols_per_pair"][src, tgt], view["conditioner_symbols_per_pair"][src, tgt]):
                                np.testing.assert_array_equal(actual, rebuilt)
                        try:
                            result = target_bootstrap_pair(view, src, tgt, params, u_max, null_seed)
                            if not np.isfinite(result["p_value"]) or not np.isfinite(result["raw_te"]):
                                raise ValueError("Nonfinite pair statistic")
                            row.update(available=True, raw_te_nats=result["raw_te"], ete_nats=result["ete"],
                                       p_value=result["p_value"], null_mean_nats=result["null_mean"],
                                       null_model=result["model"])
                            if regime == "learned":
                                learned_p[src, tgt] = result["p_value"]
                            try:
                                row.update(reference.matched(arrays, seed))
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row["continuous_error"] = str(exc)
                            try:
                                row["null_diagnostics"] = null_diagnostics(view, src, tgt, u_max, null_seed)
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row["null_diagnostic_error"] = str(exc)
                            if case == "pca_common_driver" and regime == "generating_lag_control":
                                row["driver_recovery"] = driver_recovery(train, evaluation, arrays, meta)
                            if case.startswith("native_envelope_"):
                                # Separate scalar endpoint has the analytic population reference.
                                t = arrays["t"] + (meta["embedding_dimension"] - 1) * meta["embedding_delay"]
                                tr = arrays["train_t"] + (meta["embedding_dimension"] - 1) * meta["embedding_delay"]
                                logs, train_logs = np.log(evaluation), np.log(train)
                                conditioners = [r for r in range(5) if r not in (src, tgt)]
                                z = np.column_stack([logs[tgt, t - 1], *(logs[r, t - lags[r, tgt]] for r in conditioners)])
                                zt = np.column_stack([train_logs[tgt, tr - 1], *(train_logs[r, tr - lags[r, tgt]] for r in conditioners)])
                                row["scalar_log_cmi_nats"] = reference.estimate(
                                    logs[src, t - lags[src, tgt], None], logs[tgt, t, None], z,
                                    train_logs[src, tr - lags[src, tgt], None], train_logs[tgt, tr, None], zt, seed)
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            if row["available"]:
                                row["additional_diagnostic_error"] = f"{type(exc).__name__}: {exc}"
                            else:
                                row["invalid_reason"] = f"{type(exc).__name__}: {exc}"
                        records.append(row)
                        stream.write(json.dumps(json_safe(row)) + "\n")
                        stream.flush()
                if case in protocol["linear_network_cases"]:
                    for src in range(5):
                        for tgt in range(5):
                            if src == tgt or np.isfinite(learned_p[src, tgt]):
                                continue
                            try:
                                result = target_bootstrap_pair(meta, src, tgt, params, u_max,
                                                               900000 + seed * 100 + src * 5 + tgt)
                                learned_p[src, tgt] = result["p_value"]
                            except (ValueError, np.linalg.LinAlgError):
                                pass  # Saved as unavailable, never replaced by a nonedge.
                    mask = rejection_mask(learned_p)
                    network = {"case": case, "seed": seed, **score(mask, truth, assessed, learned_p),
                               "p_values": learned_p, "rejection_mask": mask}
                    networks.append(json_safe(network))
                    with (args.output / "networks.jsonl").open("a") as network_stream:
                        network_stream.write(json.dumps(json_safe(network)) + "\n")
                print(f"{case} seed={seed} complete ({time.monotonic() - started:.1f}s)", flush=True)
    final = file_hashes(PRODUCTION)
    if frozen != final:
        raise RuntimeError("Production files changed during diagnostics")
    report = {"protocol": protocol, "runtime": runtime, "production_unchanged": True,
              "fixture_count": len(fixtures), "pair_record_count": len(records), "fixtures": fixtures,
              "summary": summarize(records), "linear_networks": networks,
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "RESULTS.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")
    print(args.output / "RESULTS.json", flush=True)


if __name__ == "__main__":
    main()
