"""Layer A benchmark: analytic checks, conditioning challenges, repeated runs.

Run from any directory with the project environment:
    .venv/bin/python scripts/validate_te_baseline.py

Imports the scientific implementation unchanged. Does not require study data.
Default: 20 independent realizations per scenario, production TE/ETE settings.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.stats import f as f_distribution
from statsmodels.stats.multitest import fdrcorrection
import yaml

from validate_te_toy import ROOT, TE, json_safe, load_module, generate_roi_fixture


ROI_NAMES = ["X", "Y", "Z1", "Z2", "Z3"]
LAG = 25
CASES = ("independent_white", "independent_ar", "independent_slow_ar",
         "one_edge", "common_driver", "chain", "nonlinear_one_edge",
         "pca_common_driver", "envelope_modulated_edge")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entropy(*columns):
    """Independent empirical entropy implementation; natural logarithms."""
    _, counts = np.unique(np.column_stack(columns), axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def entropy_reference(source, target, conditioners, lag):
    """I(Y_now; X_past | Y_previous, Z_past), via four entropies."""
    now = target[lag:]
    past = source[:-lag]
    condition = [target[lag - 1:-1]] + [z[:-lag] for z in conditioners]
    return (entropy(now, *condition) + entropy(past, *condition)
            - entropy(*condition) - entropy(now, past, *condition))


def regression_reference(x, quadratic=False, lag=LAG):
    """Oracle-lag conditional regression, separate from symbolic pipeline.

    For each target, condition on its previous sample and all other candidate
    parents at the known generating lag. Test the additional source term(s).
    Quadratic features are used only for the quadratic-generating scenario.
    This reference knows the lag and feature family; it is not a matched
    300-lag discovery procedure or a general nonlinear TE estimator.
    """
    n_rois, length = x.shape
    values = np.zeros((n_rois, n_rois))
    p_values = np.full_like(values, np.nan)
    for target in range(n_rois):
        y = x[target, lag:]
        previous = x[target, lag - 1:-1]
        for source in range(n_rois):
            if source == target:
                continue
            reduced = [np.ones(length - lag), previous]
            for region in range(n_rois):
                if region in (source, target):
                    continue
                predictor = x[region, :-lag]
                reduced.append(predictor)
                if quadratic:
                    reduced.append(predictor ** 2)
            reduced = np.column_stack(reduced)
            source_terms = [x[source, :-lag]]
            if quadratic:
                source_terms.append(x[source, :-lag] ** 2)
            full = np.column_stack([reduced, *source_terms])
            residual_reduced = y - reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
            residual_full = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
            rss_reduced = float(residual_reduced @ residual_reduced)
            rss_full = float(residual_full @ residual_full)
            values[source, target] = max(0.0, 0.5 * np.log(rss_reduced / rss_full))
            q = np.linalg.matrix_rank(full) - np.linalg.matrix_rank(reduced)
            df = len(y) - np.linalg.matrix_rank(full)
            statistic = max(0.0, (rss_reduced - rss_full) / q / (rss_full / df))
            p_values[source, target] = f_distribution.sf(statistic, q, df)
    return values, p_values


def analytic_checks(core, multivariate):
    checks = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n = 32768
        x, z = rng.integers(0, 2, (2, n))
        independent = rng.integers(0, 2, n)
        copy = rng.integers(0, 2, n)
        copy[3:] = x[:-3]
        xor = rng.integers(0, 2, n)
        xor[3:] = x[:-3] ^ z[:-3]
        tests = [
            ("independent_symbols", x, independent, [], 0.0),
            ("delayed_copy_forward", x, copy, [], np.log(2)),
            ("delayed_copy_reverse", copy, x, [], 0.0),
            ("irrelevant_conditioner", x, copy, [z], np.log(2)),
            ("common_cause_fully_conditioned", x, copy, [x], 0.0),
            ("xor_unconditioned", x, xor, [], 0.0),
            ("xor_conditioned", x, xor, [z], np.log(2)),
        ]
        for name, source, target, conditioners, expected in tests:
            reference = entropy_reference(source, target, conditioners, 3)
            actual, _ = multivariate.compute_conditional_dspte_at_lag(
                source, target, conditioners, 3, 2, sparsity_threshold=1.0)
            bivariate_match = (bool(abs(core.compute_bivariate_dspte_at_lag(
                source, target, 3, 2) - actual) < 1e-12) if not conditioners else True)
            checks.append({"test": name, "seed": seed,
                           "population_te_nats": expected, "entropy_reference_nats": reference,
                           "pipeline_nats": actual,
                           "pass": bool(abs(reference - actual) < 1e-10
                                        and abs(actual - expected) < 0.01 and bivariate_match)})
        gaussian = generate_roi_fixture(n, [(0, 1, LAG, 0.8)], 0.0, seed)
        estimate, _ = regression_reference(gaussian)
        expected = 0.5 * np.log(1 + 0.8 ** 2)
        checks.append({"test": "gaussian_analytic_reference", "seed": seed,
                       "population_te_nats": expected,
                       "reference_nats": estimate[0, 1],
                       "pass": bool(abs(estimate[0, 1] - expected) < 0.02
                                    and estimate[1, 0] < 0.01)})
    return checks


def make_fixture(case, seed, n_samples):
    if case == "envelope_modulated_edge":
        from envelope_fixture import make_envelope_fixture
        return make_envelope_fixture(seed, n_samples, LAG)
    edges, self_coefficient = [], 0.8
    if case == "independent_white":
        self_coefficient = 0.0
    elif case == "independent_slow_ar":
        self_coefficient = 0.98
    elif case == "one_edge":
        edges = [(0, 1, LAG, 0.8)]
    elif case == "common_driver":
        edges = [(0, 1, LAG, 0.8), (0, 2, LAG, 0.8)]
    elif case == "chain":
        edges = [(0, 1, LAG, 0.8), (1, 2, LAG, 0.8)]
    elif case not in ("independent_ar", "nonlinear_one_edge", "pca_common_driver", "envelope_modulated_edge"):
        raise ValueError(case)
    if case in ("nonlinear_one_edge", "pca_common_driver"):
        burn = 1000
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(8, n_samples + burn))
        latent = np.zeros_like(noise)
        for t in range(1, latent.shape[1]):
            latent[:, t] = 0.8 * latent[:, t - 1] + noise[:, t]
        if case == "nonlinear_one_edge":
            x = latent[:5].copy()
            for t in range(1, x.shape[1]):
                x[1, t] = 0.8 * x[1, t - 1] + noise[1, t]
                if t >= LAG:
                    x[1, t] += 0.3 * (x[0, t - LAG] ** 2 - 1 / (1 - 0.8 ** 2))
            edges = [(0, 1, LAG, 0.3)]
        else:
            # U dominates two conditioners; their small difference recovers G.
            # Per-ROI z-scoring cannot remove this within-signal mixture.
            common, nuisance = latent[5], latent[6]
            x = latent[:5].copy()
            x[2] = nuisance + 0.15 * common
            x[3] = nuisance - 0.15 * common
            for t in range(1, x.shape[1]):
                for region in (0, 1):
                    x[region, t] = 0.8 * x[region, t - 1] + noise[region, t]
                    if t >= LAG:
                        x[region, t] += 0.8 * common[t - LAG]
        x = x[:, burn:]
    else:
        x = generate_roi_fixture(n_samples, edges, self_coefficient, seed)
    truth = np.zeros((5, 5), dtype=bool)
    assessed = ~np.eye(5, dtype=bool)
    for source, target, _, _ in edges:
        truth[source, target] = True
    if case == "pca_common_driver":
        # Mixed observations have no unique full five-node structural graph.
        # Score ONLY the absent direct X→Y and Y→X links, not all 20 slots.
        assessed[:] = False
        assessed[0, 1] = assessed[1, 0] = True
    return x, truth, assessed, {
        "case": case, "seed": seed, "n_samples": n_samples, "sfreq_hz": 25.0,
        "burn_in": 1000, "self_coefficient": self_coefficient,
        "edges": edges, "lag_samples": LAG,
        "quadratic_source": case == "nonlinear_one_edge",
        "pca_mixture": ("Z1=U+0.15G; Z2=U-0.15G; X/Y driven by G at lag 25; score X↔Y only"
                        if case == "pca_common_driver" else None)}


def persist_fixture(path, x, truth, assessed, metadata):
    """Existing inputs are verified, never silently regenerated differently."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not (np.array_equal(saved["roi_signals"], x)
                    and np.array_equal(saved["truth"], truth)
                    and np.array_equal(saved["assessed"], assessed)
                    and str(saved["metadata_json"]) == json.dumps(metadata, sort_keys=True)):
                raise ValueError(f"Frozen fixture differs: {path}; use a new output directory.")
    else:
        np.savez_compressed(path, roi_signals=x, truth=truth, assessed=assessed,
                            metadata_json=json.dumps(metadata, sort_keys=True))
    return sha256(path)


def rejection_mask(p_values):
    offdiag = ~np.eye(len(p_values), dtype=bool)
    valid = offdiag & np.isfinite(p_values)
    mask = np.zeros_like(valid)
    mask[valid] = fdrcorrection(p_values[valid], alpha=0.05)[0]
    return mask


def score(mask, truth, assessed, p_values):
    true = truth & assessed
    absent = ~truth & assessed
    tp = int(np.count_nonzero(mask & true))
    fp = int(np.count_nonzero(mask & absent))
    invalid = int(np.count_nonzero(assessed & ~np.isfinite(p_values)))
    return {"true_positives": tp, "false_positives": fp,
            "true_edges": int(true.sum()), "nonedges": int(absent.sum()),
            "invalid_inference_edges": invalid,
            "exact_graph": bool(invalid == 0 and np.array_equal(mask[assessed], truth[assessed]))}


def wilson(successes, n):
    z = 1.959963984540054
    probability = successes / n
    denominator = 1 + z * z / n
    centre = (probability + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(probability * (1 - probability) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, centre - radius), min(1.0, centre + radius)]


def summarize(records):
    result = {}
    for case in CASES:
        rows = [r for r in records if r["case"] == case]
        if not rows:
            continue
        summary = {"n_realizations": len(rows)}
        for method in ("pipeline", "reference"):
            scores = [r[method] for r in rows]
            failures = sum(s["false_positives"] > 0 for s in scores)
            interval = wilson(failures, len(rows))
            total_true = sum(s["true_edges"] for s in scores)
            fp = np.asarray([s["false_positives"] for s in scores])
            invalid_realizations = sum(s["invalid_inference_edges"] > 0 for s in scores)
            null_case = case.startswith("independent_")
            summary[method] = {
                "mean_false_connections": float(fp.mean()),
                "false_connections_min_max": [int(fp.min()), int(fp.max())],
                "false_connections_std": float(fp.std(ddof=1)) if len(fp) > 1 else None,
                "invalid_realizations": invalid_realizations,
                "realizations_with_any_false_connection": failures,
                "any_false_connection_rate": failures / len(rows),
                "any_false_connection_wilson_95": interval,
                "true_edge_detection_fraction": (sum(s["true_positives"] for s in scores) / total_true
                                                 if total_true else None),
                "exact_assessed_graph_fraction": sum(s["exact_graph"] for s in scores) / len(rows),
                "empty_network_5pct_gate": (
                    "INVALID" if invalid_realizations else "FAIL" if interval[0] > 0.05 else
                    "PASS" if interval[1] <= 0.05 else "INCONCLUSIVE") if null_case else "NOT_APPLICABLE",
            }
        lag_errors = [error for r in rows for error in r["true_edge_lag_errors_samples"]]
        summary["median_true_edge_lag_error_samples"] = float(np.median(lag_errors)) if lag_errors else None
        summary["ng_target_met_fraction"] = sum(r["ng_target_met"] for r in rows) / len(rows)
        summary["mean_pc1_retained_variance"] = float(np.mean([r["mean_pc1_evr"] for r in rows]))
        result[case] = summary
    return result


def pca_compression_control(core, multivariate):
    """Isolate compression on signed, standardized conditioners, before Hilbert.

    A passing result confirms the challenge construction: all conditioners can
    recover G, while PC1 largely omits it. It does not mean PC1 is adequate.
    """
    checks = []
    for seed in (1000, 1001, 1002):
        x, _, _, _ = make_fixture("pca_common_driver", seed, 32768)
        g = (x[2] - x[3]) / 0.3
        conditioners = x[2:5]
        conditioners = (conditioners - conditioners.mean(axis=1, keepdims=True)) / conditioners.std(axis=1, keepdims=True)
        embedded = [core.uniform_embed(z, 2, 1) for z in conditioners]
        scores, meta = multivariate.compress_conditioners_pca(embedded)
        full = np.column_stack([np.ones(len(g) - 1), *embedded])
        predicted = full @ np.linalg.lstsq(full, g[1:], rcond=None)[0]
        r2_full = float(1 - np.sum((g[1:] - predicted) ** 2) / np.sum((g[1:] - g[1:].mean()) ** 2))
        r2_pc1 = float(np.corrcoef(scores[:, 0], g[1:])[0, 1] ** 2)
        checks.append({"seed": seed, "full_conditioners_driver_r2": r2_full,
                       "pc1_driver_r2": r2_pc1,
                       "pc1_explained_variance": meta["cumulative_explained_variance"],
                       "challenge_verified": bool(r2_full > 0.99 and r2_pc1 < 0.1)})
    return checks


def boundary_checks(p4, config):
    rng = np.random.default_rng(17)
    checks = []
    for name, n in (("constant_roi", 1351), ("missing_roi", 1351), ("too_short", 3)):
        x = rng.normal(size=(5, n))
        if name == "constant_roi":
            x[0] = 0
        elif name == "missing_roi":
            x[0] = np.nan
        try:
            matrix, _, _ = p4.compute_amplitude_conditional_dste_matrix(x, config, ROI_NAMES)
            if name == "constant_roi":
                passed = bool(np.isfinite(matrix).all() and np.allclose(matrix[0], 0)
                              and np.allclose(matrix[:, 0], 0))
                detail = "Constant ROI should have zero raw transfer."
            elif name == "missing_roi":
                passed = bool(np.isnan(matrix[0, 1:]).all() and np.isnan(matrix[1:, 0]).all())
                detail = "Unavailable connections should be marked unavailable, not numeric zero."
            else:
                passed = bool(np.isnan(matrix[~np.eye(5, dtype=bool)]).all())
                detail = "Three samples should be rejected or marked insufficient for this configuration."
        except (ValueError, RuntimeError) as exc:
            passed = name in ("too_short", "missing_roi")
            detail = f"Explicit rejection: {type(exc).__name__}: {exc}"
        except Exception as exc:
            passed, detail = False, f"Unexpected {type(exc).__name__}: {exc}"
        checks.append({"test": name, "pass": passed, "detail": detail})
    return checks


def write_report(path, report):
    checks = report["analytic_checks"]
    lines = ["# Layer A baseline results", "",
             f"Completed {len(report['records'])} scenario/seed runs; {report['n_seeds']} seeds per scenario.", "",
             "[Open the result figure](summary.png).", "",
             "## What is implemented", "",
             "- Seven symbolic reference cases across three seeds, plus three Gaussian analytic-reference checks.",
             "- Original eight scenarios plus an exactly reconstructed envelope-domain edge control.",
             "- Independent conditional-regression reference at the known lag; independently trained joint-envelope Phase 4/ETE.",
             "- Persisted inputs, input/source/config hashes, per-run matrices, repeated-run metrics, and boundary checks.", "",
             "## Exact-answer and input checks", "",
             f"- Analytic/reference checks: **{sum(c['pass'] for c in checks)}/{len(checks)} passed**."]
    for check in report["boundary_checks"]:
        lines.append(f"- {check['test']}: **{'PASS' if check['pass'] else 'FAIL'}**. {check['detail']}")
    controls = report["pca_compression_control"]
    lines += [f"- PCA challenge construction: **{sum(c['challenge_verified'] for c in controls)}/{len(controls)} verified**. "
              "Full signed conditioners recover the common driver; PC1 largely omits it. This verifies a difficult fixture, not a passing pipeline."]
    lines += ["", "## Repeated-run results", ""]
    for case, row in report["summary"].items():
        p, reference = row["pipeline"], row["reference"]
        lines += [f"### {case}", "",
                  f"- Current pipeline: mean **{p['mean_false_connections']:.2f}** extra connections; "
                  f"range {p['false_connections_min_max']}; any extra connection in "
                  f"{p['realizations_with_any_false_connection']}/{row['n_realizations']} realizations.",
                  f"- Oracle-lag regression reference: mean **{reference['mean_false_connections']:.2f}** extra connections; "
                  f"any extra in {reference['realizations_with_any_false_connection']}/{row['n_realizations']} realizations.",
                  f"- Realizations with unavailable/nonfinite inference: pipeline {p['invalid_realizations']}; reference {reference['invalid_realizations']}."]
        if p["true_edge_detection_fraction"] is not None:
            lines.append(f"- True-edge detection: pipeline {p['true_edge_detection_fraction']:.1%}; "
                         f"reference {reference['true_edge_detection_fraction']:.1%}. "
                         f"Median pipeline lag error: {row['median_true_edge_lag_error_samples']:.1f} samples.")
        if case.startswith("independent_"):
            low, high = p["any_false_connection_wilson_95"]
            lines.append(f"- Pipeline empty-network gate: **{p['empty_network_5pct_gate']}**; "
                         f"95% Wilson interval for any false connection: {low:.1%}–{high:.1%}.")
        lines.append("")
    lines += ["## Interpretation and limits", "",
              f"These are controlled Layer A tests, with {(report['n_samples'] - 1) / 25:g}-second arbitrary-unit inputs; Layers B/C are not implemented.", "",
              "The binary/XOR checks validate count arithmetic against independent entropy calculations and known population limits. "
              "The Gaussian analytic check validates the separate regression reference, not the envelope/NG pipeline.", "",
              "The regression reference knows the generating lag and, for the quadratic case, the feature family. "
              "It receives signed signals. It is an oracle control, not an equivalent estimator or a general nonlinear reference.", "",
              "The reference matrix called reference_te is a Gaussian residual-variance information score; "
              "it is not an exact nonlinear TE value in the quadratic scenario. Its feature-aware F-test checks the specified quadratic parent.", "",
              "Graph disagreements in connected cases can reflect transformation/history loss as well as inference errors. "
              "The mixed-conditioner PCA challenge scores only the absent X↔Y direct links; it does not assume a full five-node structural graph.", "",
              "The separate PCA control uses signed standardized conditioners before Hilbert to isolate compression loss. "
              "Its end-to-end companion also includes envelope/symbol/history effects, so an end-to-end failure alone does not isolate PCA.", "",
              "The empty-network gate targets a 5% probability of any inferred edge under the complete null. "
              "It uses a 95% Wilson interval over independent realizations, not over correlated edges. "
              "A 20-seed pilot can expose gross failures but cannot certify a 5% target even with zero failures. "
              "Sensitivity/lag acceptance targets and larger held-out calibration remain decisions for the advisor.", "",
              "The repaired pipeline uses separate PCA-score quantizers, explicit unsupported/missing estimates, "
              "independently selected source/conditioner lags, aligned joint conditioning, and a reduced-target "
              "log-envelope AR/block-residual bootstrap with plus-one p-values. "
              "A successful runner exit means execution completed; inspect the scientific PASS/FAIL/INCONCLUSIVE results.", "",
              "Rerun: `.venv/bin/python scripts/validate_te_baseline.py`. "
              "Use `--n-seeds` and `--output-dir` for a larger independent run; existing inputs are verified before reuse.", ""]
    path.write_text("\n".join(lines))


def plot_summary(path, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = list(report["summary"])
    label_map = dict(zip(CASES, ["White", "AR", "Slow AR", "One edge", "Fork", "Chain", "Quadratic", "PCA driver", "Envelope edge"]))
    labels = [label_map[case] for case in cases]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    colours = {"pipeline": "#1565a7", "reference": "#777777"}
    names = {"pipeline": "Current Phase 4/ETE", "reference": "Oracle-lag regression"}
    for method, offset in (("pipeline", -0.18), ("reference", 0.18)):
        means, deviations = [], []
        for case in cases:
            rows = [r[method] for r in report["records"] if r["case"] == case]
            fractions = np.asarray([r["false_positives"] / r["nonedges"] * 100 for r in rows])
            means.append(fractions.mean())
            deviations.append(fractions.std(ddof=1) if len(fractions) > 1 else 0)
        axes[0].bar(np.arange(len(cases)) + offset, means, width=0.34,
                    yerr=deviations, capsize=2, color=colours[method], label=names[method])
        nulls = [report["summary"][c][method] for c in cases if c.startswith("independent_")]
        rates = np.asarray([r["any_false_connection_rate"] * 100 for r in nulls])
        intervals = np.asarray([r["any_false_connection_wilson_95"] for r in nulls]) * 100
        errors = np.vstack([np.maximum(0, rates - intervals[:, 0]), np.maximum(0, intervals[:, 1] - rates)])
        axes[1].errorbar(np.arange(3) + offset, rates, yerr=errors, fmt="o", capsize=4,
                         color=colours[method], label=names[method])
    axes[0].set_xticks(range(len(cases)), labels, rotation=35, ha="right")
    axes[0].set_ylabel("Assessed nonedges called significant (%)")
    axes[0].set_xlabel("Simulation scenario")
    axes[0].set_title("Extra connections: mean ± SD across realizations", fontsize=11)
    axes[1].set_xticks(range(3), labels[:3])
    axes[1].set_xlabel("Empty-network scenario")
    axes[1].set_ylabel("Realizations with any inferred edge (%)")
    axes[1].set_title("Empty-network error: 95% Wilson intervals", fontsize=11)
    axes[1].axhline(5, color="black", linestyle=":", lw=1, label="5% target")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"Layer A pilot: {report['n_seeds']} independent realizations per scenario", fontsize=14)
    fig.supxlabel("Source: saved Layer A v3 runs; BH across 20 edges per run. PCA challenge scores only X↔Y.\n"
                  "Reference knows the lag and feature family; it uses signed signals. These are different inference procedures.", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_fixture(task):
    """Evaluate one independent realization; only its own files are written."""
    import logging
    import warnings
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    case, seed, n_samples, config, fixtures, run = task
    p4 = load_module("baseline_worker_p4", TE / "phase_4/14_amplitude_dste.py")
    ete = load_module("baseline_worker_ete", TE / "11_symbolic_ete_core.py")
    core, multivariate = p4._get_core(), p4._get_multivariate()
    signal = config["stage_e_transfer_entropy"]["signal"]
    started = time.perf_counter()
    x, truth, assessed, metadata = make_fixture(case, seed, n_samples)
    name = f"{case}_seed-{seed}_n-{n_samples}.npz"
    fixture_hash = persist_fixture(fixtures / name, x, truth, assessed, metadata)
    reference_input = x
    if case == "envelope_modulated_edge":
        from scipy.signal import hilbert
        reference_input = np.abs(hilbert(x, axis=1))
    reference_te, reference_p = regression_reference(reference_input, case == "nonlinear_one_edge")
    training_seed = 100000 + seed
    training, training_truth, training_assessed, training_metadata = make_fixture(case, training_seed, n_samples)
    training_name = f"{case}_training-seed-{training_seed}_n-{n_samples}.npz"
    training_hash = persist_fixture(fixtures / training_name, training, training_truth, training_assessed, training_metadata)
    matrices, meta = ete.compute_symbolic_ete_matrix(
        p4.compute_amplitude_conditional_dste_matrix, x, config, ROI_NAMES, "phase_4",
        history_training_data=training)
    raw_meta = meta["raw_metadata"]
    amp, taus = p4.extract_amplitude_matrix(x, config)
    embedded = [core.uniform_embed(a, signal["embedding_dimension"], min(taus)) for a in amp]
    evr = [multivariate.compress_conditioners_pca(
        [embedded[i] for i in range(5) if i not in (s, t)])[1]["cumulative_explained_variance"]
        for s in range(5) for t in range(5) if s != t]
    matrix_name = f"{case}_seed-{seed}_matrices.npz"
    np.savez_compressed(run / matrix_name, **matrices,
                        reference_te=reference_te, reference_p=reference_p)
    record = {"case": case, "seed": seed, "fixture": name, "fixture_sha256": fixture_hash,
              "matrices": matrix_name,
              "reference_input_domain": "amplitude_envelopes" if case == "envelope_modulated_edge" else "signed_signals",
              "training_seed": training_seed, "training_fixture": training_name,
              "training_fixture_sha256": training_hash,
              "history_lags": raw_meta.get("history_lags"),
              "selected_pca_evr": [v["pca_meta"]["cumulative_explained_variance"]
                  for v in raw_meta.get("pair_diagnostics", {}).values() if v.get("pca_meta")],
              "pipeline": score(rejection_mask(matrices["p_value"]), truth, assessed, matrices["p_value"]),
              "reference": score(rejection_mask(reference_p), truth, assessed, reference_p),
              "true_edge_lag_errors_samples": np.abs(matrices["delay"][truth] - LAG).tolist(),
              "ng_ndis": raw_meta["nDis"],
              "ng_target_met": bool(raw_meta["nDis"] < config["stage_e_transfer_entropy"]["phase_4"]["ndis_threshold"]),
              "mean_pc1_evr": float(np.mean(evr)),
              "n_pairs_fallback": raw_meta["n_pairs_fallback"],
              "elapsed_seconds": time.perf_counter() - started}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=1351)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/simulated/te_baseline")
    parser.add_argument("--workers", type=int, default=1, help="Independent benchmark worker processes.")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--pca-components", type=int, choices=[1, 2])
    parser.add_argument("--symbols", type=int, choices=[3, 4])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Need at least one worker.")
    if args.n_seeds < 1 or args.n_samples <= 300:
        parser.error("Need positive n-seeds and more than 300 samples.")
    import logging
    import warnings
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    if args.pca_components is not None:
        config["stage_e_transfer_entropy"]["phase_4"]["conditional_pca"]["n_components"] = args.pca_components
    if args.symbols is not None:
        config["stage_e_transfer_entropy"]["phase_4"]["k0_max"] = args.symbols
    signal = config["stage_e_transfer_entropy"]["signal"]
    if signal["sfreq"] != 25.0 or not LAG <= signal["u_max"] < args.n_samples:
        raise ValueError("Inputs use 25 Hz; lag search must include true lag 25 and fit inside the input length.")
    p4 = load_module("baseline_p4", TE / "phase_4/14_amplitude_dste.py")
    ete = load_module("baseline_ete", TE / "11_symbolic_ete_core.py")
    core, multivariate = p4._get_core(), p4._get_multivariate()
    out = args.output_dir.resolve()
    fixtures = out / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    run = out / "runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    report = {"protocol": "layer_a_v3", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "n_seeds": args.n_seeds, "seed_start": args.seed_start, "n_samples": args.n_samples,
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "config": config["stage_e_transfer_entropy"], "config_sha256": sha256(ROOT / "config.yaml"),
              "effective_config_sha256": hashlib.sha256(json.dumps(config["stage_e_transfer_entropy"], sort_keys=True).encode()).hexdigest(),
              "overrides": {"pca_components": args.pca_components, "symbols": args.symbols},
              "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                  (Path(__file__).resolve(), ROOT / "scripts/validate_te_toy.py", TE / "utils_te.py",
                   TE / "phase_1/01_bivariate_dspte_core.py", TE / "phase_2/06_multivariate_dspte.py",
                   TE / "phase_4/14_amplitude_dste.py", TE / "11_symbolic_ete_core.py", TE / "conditional_te.py", TE / "joint_history_te.py", ROOT / "scripts/envelope_fixture.py")},
              "numpy_version": np.__version__, "analytic_checks": analytic_checks(core, multivariate),
              "boundary_checks": boundary_checks(p4, config),
              "pca_compression_control": pca_compression_control(core, multivariate), "records": []}
    print(f"Analytic checks: {sum(c['pass'] for c in report['analytic_checks'])}/{len(report['analytic_checks'])}", flush=True)
    tasks = [(case, seed, args.n_samples, config, fixtures, run)
             for case in args.cases for seed in range(args.seed_start, args.seed_start + args.n_seeds)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for record in executor.map(evaluate_fixture, tasks):
            report["records"].append(record)
            (run / "results.partial.json").write_text(json.dumps(json_safe(report), indent=2, allow_nan=False))
            print(f"{record['case']} seed={record['seed']}: pipeline extra={record['pipeline']['false_positives']} "
                  f"reference extra={record['reference']['false_positives']} ({record['elapsed_seconds']:.1f}s)", flush=True)
    report["summary"] = summarize(report["records"])
    (run / "results.json").write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    (run / "results.partial.json").unlink()
    plot_summary(run / "summary.png", report)
    write_report(run / "RESULTS.md", report)
    (out / "LATEST.txt").write_text(str(run.relative_to(out)) + "\n")
    print(f"Completed. Results: {run / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
