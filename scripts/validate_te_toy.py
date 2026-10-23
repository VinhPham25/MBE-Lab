"""Small, reproducible audit fixtures; does not change the scientific pipeline.

Run: .venv/bin/python scripts/validate_te_toy.py
Saves fixtures/results under data/simulated/te_toy/ (or --output-dir).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy
from statsmodels.stats.multitest import fdrcorrection
import yaml

ROOT = Path(__file__).resolve().parents[1]
TE = ROOT / "code/stage_e_transfer_entropy"
for path in (ROOT / "code", TE):
    sys.path.insert(0, str(path))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def generate_roi_fixture(n_samples, edges, self_coefficient, seed):
    """Stable delayed linear network; edges are (source, target, lag, weight).

    All graphs below are acyclic apart from stable self-history. Independent
    unit-variance Gaussian innovations, 1000 burn-in samples, arbitrary units.
    This is an estimator-input benchmark, not an optical/hemodynamic simulator.
    """
    burn = 1000
    rng = np.random.default_rng(seed)
    innovation = rng.normal(size=(5, n_samples + burn))
    x = np.zeros_like(innovation)
    for t in range(1, x.shape[1]):
        x[:, t] = self_coefficient * x[:, t - 1] + innovation[:, t]
        for source, target, lag, weight in edges:
            if t >= lag:
                x[target, t] += weight * x[source, t - lag]
    return x[:, burn:]


def symbol_sanity(core, multivariate, out):
    rng = np.random.default_rng(42)
    source = rng.integers(0, 2, 4096)
    target = rng.integers(0, 2, 4096)
    target[3:] = source[:-3]
    conditioner = rng.integers(0, 2, 4096)
    np.savez_compressed(out / "binary_delayed_copy.npz", source=source,
                        target=target, conditioner=conditioner, true_lag=3)
    forward = core.compute_bivariate_dspte_at_lag(source, target, 3, 2)
    reverse = core.compute_bivariate_dspte_at_lag(target, source, 3, 2)
    conditional, _ = multivariate.compute_conditional_dspte_at_lag(
        source, target, [conditioner], 3, 2, sparsity_threshold=1.0)
    no_conditioner, _ = multivariate.compute_conditional_dspte_at_lag(
        source, target, [], 3, 2, sparsity_threshold=1.0)
    assert abs(forward - np.log(2)) < 0.02
    assert reverse < 0.02
    assert abs(forward - no_conditioner) < 1e-12
    assert abs(conditional - np.log(2)) < 0.02
    return {"population_forward_nats": float(np.log(2)),
            "population_reverse_nats": 0.0, "estimated_forward_nats": forward,
            "estimated_reverse_nats": reverse,
            "estimated_conditional_nats": conditional,
            "no_conditioner_matches_bivariate": True,
            "scope": "Counting estimator only; bypasses Hilbert, NG and PCA."}


def pca_sign_probe(multivariate):
    # A PCA loading and its negative describe the same subspace. A correctly
    # transported quantizer would change at most symbol names under this sign
    # change, preserving the partition (and all information measures).
    scores = np.linspace(-3, 3, 601)[:, None]
    codebook = np.array([[-1.0, 0.0], [0.0, 0.0],
                         [0.2, 0.0], [2.0, 0.0]])
    positive = multivariate.symbolise_pca_conditioner(scores, codebook)
    negative = multivariate.symbolise_pca_conditioner(-scores, codebook)
    contingency = np.zeros((4, 4), dtype=int)
    np.add.at(contingency, (positive, negative), 1)
    bijective = bool(np.all((contingency > 0).sum(axis=0) <= 1)
                     and np.all((contingency > 0).sum(axis=1) <= 1))
    assert not bijective
    return {"partitions_equivalent_up_to_relabeling": bijective,
            "contingency_positive_vs_negative_scores": contingency,
            "scope": "Diagnostic counterexample using an illustrative codebook."}


def inspect_saved_missing_rois():
    directory = (ROOT / "outputs/stage_e_transfer_entropy/expert-novice/"
                 "phase_4_amplitude_dste/te_connectivity")
    rows = []
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=True) as saved:
            rois = saved["roi_names_used"].tolist()
            if len(rois) == 5:
                continue
            labels = saved["connection_labels"].tolist()
            unavailable = [i for i, label in enumerate(labels)
                           if any(r not in rois for r in label.split("→"))]
            values = np.concatenate([saved[k] for k in saved.files
                                     if k.endswith("_connectivity")], axis=1)
            rows.append({"file": str(path.relative_to(ROOT)), "valid_rois": rois,
                         "unavailable_connections": len(unavailable),
                         "windows": values.shape[1],
                         "unavailable_entries": values[unavailable].size,
                         "unavailable_entries_stored_as_zero":
                         int(np.count_nonzero(values[unavailable] == 0))})
    return rows


def lag_selection_probe(raw_meta, matrices, multivariate, ete):
    """Compare fixed-lag and max-search nulls for one null-data pair."""
    source, target = raw_meta["symbol_seqs"][:2]
    z = [raw_meta["z_composite_per_pair"][(0, 1)]]
    k0 = raw_meta["k0"]
    lag = int(matrices["delay"][0, 1])
    observed = float(matrices["raw"][0, 1])
    n_surrogates = 99
    rng = np.random.default_rng(42)
    fixed, searched = [], []
    for _ in range(n_surrogates):
        shifted = ete.generate_circular_shift_surrogate(
            source, max(1, round(0.05 * len(source))), rng)
        profile = np.asarray([
            multivariate.compute_conditional_dspte_at_lag(
                shifted, target, z, u, k0, sparsity_threshold=0.95)[0]
            for u in range(1, 301)])
        fixed.append(profile[lag - 1])
        searched.append(profile.max())
    return {"pair": [0, 1], "selected_lag_samples": lag,
            "n_surrogates": n_surrogates, "searched_lags": 300,
            "observed_raw_nats": observed,
            "plus_one_p_fixed_selected_lag":
            (1 + int(np.count_nonzero(np.asarray(fixed) >= observed))) / 100,
            "plus_one_p_repeat_max_search":
            (1 + int(np.count_nonzero(np.asarray(searched) >= observed))) / 100,
            "scope": "Same 99 shifts for both nulls; codebook/PCA held fixed. Single pair only; not a complete conditional-null validation."}


def inspect_cached_first_windows(p4, config):
    """Read-only first-trial diagnostics when the archived cohort is present."""
    import mne
    rows = []
    multivariate, core = p4._get_multivariate(), p4._get_core()
    te_config = config["stage_e_transfer_entropy"]
    for subject in te_config["subjects"]["Expert"] + te_config["subjects"]["Novice"]:
        fif = ROOT / ("outputs/stage_b_processed/processed_data/expert-novice/"
                      f"sub-{subject}_task-ExpNovPatternCutting_desc-preprocessed_nirs_raw.fif")
        caches = [ROOT / (f"outputs/stage_d_granger/linear_gc/expert-novice/roi_signals/sub-{subject}_roi_signals.npz"),
                  ROOT / f"outputs/stage_e_transfer_entropy/expert-novice/roi_signals/sub-{subject}_roi_signals.npz"]
        cache = next((p for p in caches if p.exists()), None)
        if cache is None or not fif.exists():
            continue
        raw = mne.io.read_raw_fif(fif, preload=False, verbose=False)
        events, _ = mne.events_from_annotations(raw, event_id={"1": 1, "2": 2}, verbose=False)
        start_event = events[events[:, 2] == 1][0, 0]
        start_seconds = (start_event - raw.first_samp) / raw.info["sfreq"]
        with np.load(cache, allow_pickle=True) as saved:
            start = round(start_seconds * float(saved["sfreq"]))
            x = saved["data"][:, start:start + 1351]
            roi_names = saved["roi_names"].tolist()
        if x.shape[1] != 1351:
            continue
        amp, taus = p4.extract_amplitude_matrix(x, config)
        _, symbol_meta = p4.symbolise_multivariate_amplitude(amp, taus, config, roi_names)
        embedded = [core.uniform_embed(a, 2, min(taus)) for a in amp]
        evr = [multivariate.compress_conditioners_pca(
            [embedded[i] for i in range(len(embedded)) if i not in (s, t)])[1]["cumulative_explained_variance"]
            for s in range(len(embedded)) for t in range(len(embedded)) if s != t]
        rows.append({"subject": subject, "roi_names": roi_names,
                     "roi_cache": str(cache.relative_to(ROOT)),
                     "first_trial_start_seconds": start_seconds,
                     "pc1_evr_min_median_max": [min(evr), float(np.median(evr)), max(evr)],
                     "pairs_below_60pct_evr": int(np.count_nonzero(np.asarray(evr) < 0.6)),
                     "pairs": len(evr), "ng_k0": symbol_meta["k0"],
                     "ng_ndis": symbol_meta["nDis"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/simulated/te_toy")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.disable(logging.CRITICAL)
    # Configure the existing dependency's log destination before pyswarms is
    # imported indirectly; its import can otherwise create <cwd>/report.log.
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    p4 = load_module("audit_p4", TE / "phase_4/14_amplitude_dste.py")
    ete = load_module("audit_ete", TE / "11_symbolic_ete_core.py")
    core = p4._get_core()
    multivariate = p4._get_multivariate()
    config_bytes = (ROOT / "config.yaml").read_bytes()
    report = {
        "date": "2026-10-21",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).resolve(), TE / "utils_te.py",
                      TE / "phase_1/01_bivariate_dspte_core.py",
                      TE / "phase_2/06_multivariate_dspte.py",
                      TE / "phase_4/14_amplitude_dste.py",
                      TE / "11_symbolic_ete_core.py")},
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "seed": 42, "sfreq_hz": 25.0, "n_samples_per_roi": 1351,
        "duration_s": 54.0, "roi_names": ["LPFC", "CPFC", "RPFC", "LM1", "SMA"],
        "settings": config["stage_e_transfer_entropy"],
        "limitations": ["One seed per graph; these are diagnostic examples, not power/FPR estimates.",
                        "ROI input only; no Stage B, HRF, optical, spatial or physiological simulation.",
                        "Known structural graph does not specify exact TE after Hilbert, quantization and compression.",
                        "Reported ETE p-values are from the existing fixed-selected-lag method and are not selection-corrected."],
        "binary_sanity": symbol_sanity(core, multivariate, out),
        "pca_sign_probe": pca_sign_probe(multivariate),
        "saved_missing_roi_audit": inspect_saved_missing_rois(),
        "cached_study_first_window_diagnostics": inspect_cached_first_windows(p4, config),
        "scenarios": {},
    }
    cases = {
        "independent_white": (0.0, []),
        "independent_ar": (0.8, []),
        "one_edge": (0.8, [(0, 1, 25, 0.8)]),
        "common_driver": (0.8, [(0, 1, 25, 0.8), (0, 2, 25, 0.8)]),
        "chain": (0.8, [(0, 1, 25, 0.8), (1, 2, 25, 0.8)]),
    }
    offdiag = ~np.eye(5, dtype=bool)
    for name, (self_coefficient, edges) in cases.items():
        print(f"Running unchanged Phase 4 + ETE: {name}", flush=True)
        x = generate_roi_fixture(1351, edges, self_coefficient, seed=42)
        adjacency = np.zeros((5, 5), dtype=int)
        for source, target, _, _ in edges:
            adjacency[source, target] = 1
        np.savez_compressed(out / f"{name}.npz", roi_signals=x,
                            adjacency=adjacency, sfreq_hz=25.0,
                            edges=np.asarray(edges, dtype=float).reshape(-1, 4),
                            self_coefficient=self_coefficient, seed=42,
                            roi_names=np.asarray(report["roi_names"]))
        matrices, meta = ete.compute_symbolic_ete_matrix(
            p4.compute_amplitude_conditional_dste_matrix, x, config,
            roi_names=report["roi_names"], method_key="phase_4")
        raw_meta = meta["raw_metadata"]
        if name == "independent_white":
            report["lag_selection_probe"] = lag_selection_probe(
                raw_meta, matrices, multivariate, ete)
        amp, taus = p4.extract_amplitude_matrix(x, config)
        tau = min(taus)
        embedded = [core.uniform_embed(row, 2, tau) for row in amp]
        evr = []
        for source in range(5):
            for target in range(5):
                if source == target:
                    continue
                _, info = multivariate.compress_conditioners_pca(
                    [embedded[i] for i in range(5) if i not in (source, target)])
                evr.append(info["cumulative_explained_variance"])
        p_values = matrices["p_value"][offdiag]
        finite = np.isfinite(p_values)
        significant = np.zeros(20, dtype=bool)
        significant[finite] = fdrcorrection(p_values[finite])[0]
        truth = adjacency[offdiag].astype(bool)
        np.savez_compressed(out / f"{name}_model_result.npz", **matrices)
        selected_meta = {k: raw_meta.get(k) for k in (
            "k0", "nDis", "tau_list", "n_pairs_fallback", "n_pairs_total",
            "mean_sparsity_pct", "mean_count_occupied", "conditioning_mode")}
        report["scenarios"][name] = {
            "generator": {"self_coefficient": self_coefficient, "edges": edges},
            "metadata": selected_meta,
            "pc1_evr_min_median_max": [min(evr), float(np.median(evr)), max(evr)],
            "raw_mean_nats": float(matrices["raw"][offdiag].mean()),
            "ete_mean_nats": float(matrices["ete"][offdiag].mean()),
            "p_below_005_count": int(np.count_nonzero(p_values < 0.05)),
            "zero_p_count": int(np.count_nonzero(p_values == 0)),
            "existing_method_bh_rejections": int(significant.sum()),
            "existing_method_bh_true_edges": int(np.count_nonzero(significant & truth)),
            "existing_method_bh_non_edges": int(np.count_nonzero(significant & ~truth)),
            "true_edge_estimates": [
                {"source": source, "target": target, "true_lag_samples": lag,
                 "raw_nats": matrices["raw"][source, target],
                 "reverse_raw_nats": matrices["raw"][target, source],
                 "selected_lag_samples": matrices["delay"][source, target],
                 "ete_nats": matrices["ete"][source, target]}
                for source, target, lag, _ in edges],
        }
    (out / "validation_summary.json").write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(f"Saved fixtures and diagnostic results to {out}")


if __name__ == "__main__":
    main()
