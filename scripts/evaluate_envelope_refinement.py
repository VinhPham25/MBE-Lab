"""Paired development/fresh evaluation of the fixed research-only TE candidate.

Development: --phase development --output NEW_DIR (seeds 8000–8009).
Evaluation: --phase evaluation --output NEW_DIR (seeds 9000–9019).
Calibration: --phase calibration --output NEW_DIR (9000–9299; all 20 edges).
Production and previous diagnostic source files are never modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

from diagnose_joint_envelope_te import (
    PRODUCTION, ROOT, TE, digest, file_hashes, fixture, pair_view, prepare,
    target_bootstrap_pair,
)
from envelope_refinement import (
    ALPHA_MEAN, ALPHA_VARIANCE, INNOVATION_BLOCK, CONTROL_CASES, adaptive_simulation,
    control_fixture, predictive_conditioners, raw_logs, simulated_pair,
)
from validate_te_baseline import rejection_mask, score, wilson
from validate_te_toy import json_safe, load_module

CASES = (
    "one_edge", "common_driver", "chain", "nonlinear_one_edge", "pca_common_driver",
    "envelope_modulated_edge", "native_envelope_edge", "native_envelope_null",
    *CONTROL_CASES,
)
NULL_CASES = ("independent_white", "independent_ar", "independent_slow_ar")
NETWORK_CASES = ("one_edge", "common_driver", "chain", *NULL_CASES,
                 "native_arch_null", "native_long_memory_null")
MODELS = ("baseline", "predictive_only", "adaptive_only", "candidate")
_P4 = None


def get_p4():
    global _P4
    if _P4 is None:
        logging.disable(logging.CRITICAL)
        sys.path.insert(0, str(ROOT / "code"))
        from utils import configure_pyswarms_logging
        configure_pyswarms_logging()
        _P4 = load_module("refinement_p4", TE / "phase_4/14_amplitude_dste.py")
    return _P4


def prepare_fixture(case, seed, config):
    if case in CONTROL_CASES:
        evaluation, truth, assessed, metadata, oracle = control_fixture(case, seed, 1351)
        train = control_fixture(case, 100000 + seed, 1351)[0]
        # prepare() recognizes post-extraction inputs by their native_ prefix.
        meta, train_vectors, test_vectors = prepare("native_envelope_control", train, evaluation, config, get_p4())
    else:
        evaluation, truth, assessed, metadata = fixture(case, seed, 1351)
        train = fixture(case, 100000 + seed, 1351)[0]
        meta, train_vectors, test_vectors = prepare(case, train, evaluation, config, get_p4())
        oracle = None
    return evaluation, train, truth, assessed, metadata, oracle, meta, train_vectors, test_vectors


def pair_assays(case):
    if case == "chain":
        return [(0, 1), (1, 2), (0, 2)]
    if case == "common_driver":
        return [(0, 1), (0, 2), (1, 2)]
    if case == "pca_common_driver":
        return [(0, 1), (1, 0)]
    return [(0, 1)]


def reference_view(case, meta, train_vectors, test_vectors, src, tgt, u_max):
    # Only these native assays use diagnostic labels, equally for all methods.
    # Ordinary fixtures and network calibration always use learned histories.
    if case not in CONTROL_CASES[:4]:
        return meta, "learned"
    lags = meta["history_lags"].copy()
    lags[src, tgt] = 1 if case in CONTROL_CASES[:3] else 25
    for region in range(5):
        if region not in (src, tgt):
            lags[region, tgt] = 25
    changed, _, _ = pair_view(meta, train_vectors, test_vectors, src, tgt, lags, u_max)
    return changed, "reference_assay"


def evaluate_task(task):
    case, seed, config, models, full_network = task
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    params = copy.deepcopy(config["stage_e_transfer_entropy"]["phase_4"]["ete"])
    evaluation, train, truth, assessed, information, oracle, meta, train_vectors, test_vectors = prepare_fixture(case, seed, config)
    native = case.startswith("native_")
    train_logs, evaluation_logs = raw_logs(train, native), raw_logs(evaluation, native)
    pairs = [(i, j) for i in range(5) for j in range(5) if i != j] if full_network else pair_assays(case)
    p_matrices = {model: np.full((5, 5), np.nan) for model in models}
    records = []
    for src, tgt in pairs:
        base, history_mode = reference_view(case, meta, train_vectors, test_vectors, src, tgt, u_max)
        null_seed = 1900000 + seed * 100 + src * 5 + tgt
        predictive = None
        representation_error = None
        try:
            predictive, state = predictive_conditioners(base, train_logs, evaluation_logs, src, tgt, u_max)
        except (ValueError, np.linalg.LinAlgError) as exc:
            representation_error = str(exc)
        simulated, adaptive_meta, adaptive_error = None, None, None
        if any(model in models for model in ("adaptive_only", "candidate")):
            try:
                simulated, adaptive_meta = adaptive_simulation(base, evaluation_logs, src, tgt, u_max,
                                                               params["n_surrogates"], null_seed)
            except (ValueError, np.linalg.LinAlgError) as exc:
                adaptive_error = str(exc)
        for model in models:
            row = {"case": case, "seed": seed, "model": model, "source": src, "target": tgt,
                   "history_mode": history_mode, "source_lag_samples": int(base["history_lags"][src, tgt]),
                   "available": False, "generating_link": bool(truth[src, tgt])}
            try:
                view = predictive if model in ("predictive_only", "candidate") else base
                if view is None:
                    raise ValueError("Predictive representation unavailable: " + str(representation_error))
                if model in ("adaptive_only", "candidate"):
                    if simulated is None:
                        raise ValueError("Adaptive null unavailable: " + str(adaptive_error))
                    result = simulated_pair(view, src, tgt, simulated, u_max)
                    row["null_model"] = adaptive_meta
                else:
                    result = target_bootstrap_pair(view, src, tgt, params, u_max, null_seed)
                if not np.isfinite(result["p_value"]) or not np.isfinite(result["raw_te"]):
                    raise ValueError("Nonfinite pair inference")
                row.update(available=True, raw_te_nats=result["raw_te"], ete_nats=result["ete"],
                           p_value=result["p_value"], null_mean_nats=result["null_mean"])
                p_matrices[model][src, tgt] = result["p_value"]
                if oracle is not None and case in CONTROL_CASES[:3]:
                    # True conditional target law is a diagnostic oracle only.
                    rng = np.random.default_rng(null_seed + 1)
                    draws = oracle["mean"] + oracle["sd"] * rng.normal(size=(params["n_surrogates"], len(evaluation[0])))
                    exact = simulated_pair(view, src, tgt, draws, u_max)
                    row["oracle_p_value"] = exact["p_value"]
                    row["oracle_ete_nats"] = exact["ete"]
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["invalid_reason"] = str(exc)
            records.append(row)
    networks = []
    if full_network:
        for model, p in p_matrices.items():
            networks.append({"case": case, "seed": seed, "model": model,
                             **score(rejection_mask(p), truth, assessed, p), "p_values": p})
    return json_safe({"fixture": {"case": case, "seed": seed, "evaluation_sha256": digest(evaluation),
                                 "training_sha256": digest(train), "metadata": information,
                                 "embedding_delay": meta["embedding_delay"], "k0": meta["k0"]},
                      "pairs": records, "networks": networks})


def summarize(results):
    pairs = [r for result in results for r in result["pairs"]]
    networks = [r for result in results for r in result["networks"]]
    summary = []
    keys = sorted({(r["case"], r["model"], r["source"], r["target"]) for r in pairs})
    for case, model, src, tgt in keys:
        rows = [r for r in pairs if (r["case"], r["model"], r["source"], r["target"]) == (case, model, src, tgt)]
        valid = [r for r in rows if r["available"]]
        summary.append({"case": case, "model": model, "source": src, "target": tgt, "n": len(rows),
                        "available": len(valid), "p_le_05": sum(r["p_value"] <= .05 for r in valid),
                        "p_le_0025": sum(r["p_value"] <= .0025 for r in valid),
                        "oracle_p_le_05": sum(r.get("oracle_p_value", 1) <= .05 for r in valid),
                        "oracle_n": sum("oracle_p_value" in r for r in valid),
                        "median_ete_nats": float(np.median([r["ete_nats"] for r in valid])) if valid else None,
                        "median_source_lag": float(np.median([r["source_lag_samples"] for r in rows]))})
    network_summary = []
    for case, model in sorted({(r["case"], r["model"]) for r in networks}):
        rows = [r for r in networks if (r["case"], r["model"]) == (case, model)]
        false_networks = sum(r["false_positives"] > 0 for r in rows)
        interval = wilson(false_networks, len(rows))
        network_summary.append({"case": case, "model": model, "n": len(rows),
                                "exact_graphs": sum(r["exact_graph"] for r in rows),
                                **{k: sum(r[k] for r in rows) for k in
                                   ("true_positives", "true_edges", "false_positives", "invalid_inference_edges")},
                                "any_extra_networks": false_networks, "any_extra_wilson_95": interval,
                                "empty_network_5pct_gate": ("PASS" if interval[1] <= .05 else
                                    "FAIL" if interval[0] > .05 else "INCONCLUSIVE") if case in (*NULL_CASES, "native_arch_null", "native_long_memory_null") else None})
    return {"pairs": summary, "networks": network_summary,
            "available_pair_records": sum(r["available"] for r in pairs), "pair_records": len(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "development", "evaluation", "calibration"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=(*CASES, *NULL_CASES))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    defaults = {"pilot": (7999, 1, 39), "development": (8000, 10, 500),
                "evaluation": (9000, 20, 500), "calibration": (9000, 300, 500)}
    start, count, n_surrogates = defaults[args.phase]
    cases = args.cases or (list(NULL_CASES) if args.phase == "calibration" else list(CASES))
    models = list(MODELS) if args.phase in ("pilot", "development") else ["baseline", "candidate"]
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    config["stage_e_transfer_entropy"]["phase_4"]["ete"]["n_surrogates"] = n_surrogates
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__).resolve(), ROOT / "scripts/envelope_refinement.py",
               ROOT / "scripts/diagnose_joint_envelope_te.py", ROOT / "scripts/validate_te_baseline.py",
               ROOT / "scripts/envelope_fixture.py", ROOT / "scripts/validate_te_toy.py"]
    protocol = {"phase": args.phase, "seeds": list(range(start, start + count)), "cases": cases,
                "models": models, "n_surrogates": n_surrogates, "n_samples": 1351,
                "training_seed_rule": "100000 + evaluation_seed", "production_sha256": file_hashes(PRODUCTION),
                "research_sha256": file_hashes(sources), "alpha_mean": ALPHA_MEAN,
                "alpha_variance": ALPHA_VARIANCE, "innovation_block": INNOVATION_BLOCK,
                "native_reference_assays": list(CONTROL_CASES[:4]),
                "scope": "Native common-cause/quad reference histories are diagnostic assays; all ordinary network runs use learned histories.",
                "count_statistic": "Unchanged production NG codebook, k0, two conditioner symbols, and joint count-table support rule.",
                "selection_rule": "One fixed candidate; no retuning. Development factors attribute effects. Fresh evaluation decides disposition.",
                "calibration_gate": "Original 95% Wilson network-any-extra CI: PASS iff upper<=.05; FAIL iff lower>.05; otherwise INCONCLUSIVE.",
                "promotion_rule": "No production integration unless all independent-null families pass and no supported-control/linear regression concern remains. Challenges retain separate scores.",
                "runtime": {"numpy": np.__version__, "workers": args.workers,
                            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "omp_threads": os.environ.get("OMP_NUM_THREADS")}}
    (args.output / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n")
    tasks = [(case, seed, config, models,
              case in NETWORK_CASES and args.phase in ("evaluation", "calibration"))
             for case in cases for seed in protocol["seeds"]]
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "records.jsonl").open("w") as stream:
        for result in pool.map(evaluate_task, tasks):
            results.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            if len(results) % 10 == 0 or len(results) == len(tasks):
                print(f"{args.phase}: {len(results)}/{len(tasks)} fixtures ({time.monotonic()-started:.1f}s)", flush=True)
    if file_hashes(PRODUCTION) != protocol["production_sha256"] or file_hashes(sources) != protocol["research_sha256"]:
        raise RuntimeError("Frozen source changed during run")
    report = {"protocol": protocol, "production_unchanged": True, "research_unchanged": True,
              "fixture_count": len(results), "summary": summarize(results),
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "RESULTS.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")
    print(args.output / "RESULTS.json", flush=True)


if __name__ == "__main__":
    main()
