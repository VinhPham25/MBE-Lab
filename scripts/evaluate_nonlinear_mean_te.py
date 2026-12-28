"""Full, frozen paired test of nonlinear_mean_only_v1; no fitting/tuning options.

2,860 windows: six independent-null families ×300, three observed common-cause
assays ×300, eight connected/challenge networks ×20. Native quadratic inputs
also receive a separate reference-lag assay. Every method uses 500 target draws.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import yaml

from diagnose_joint_envelope_te import PRODUCTION, ROOT, digest, file_hashes
from envelope_refinement import simulated_pair
from evaluate_envelope_refinement import prepare_fixture, reference_view
from joint_history_te import target_bootstrap_pair
from nonlinear_mean_te import RIDGE_ALPHA, compute_nonlinear_mean_pair
from validate_te_baseline import rejection_mask, score, wilson
from validate_te_toy import json_safe

NULL_CASES = ("independent_white", "independent_ar", "independent_slow_ar",
              "native_envelope_null", "native_arch_null", "native_long_memory_null")
COMMON_CASES = ("native_observed_common", "native_nonlinear_common", "native_variance_common")
CONNECTED_CASES = ("one_edge", "common_driver", "chain", "nonlinear_one_edge",
                   "pca_common_driver", "envelope_modulated_edge", "native_envelope_edge",
                   "native_quadratic_edge")
CASE_COUNTS = {**{case: 20 for case in CONNECTED_CASES},
               **{case: 300 for case in COMMON_CASES}, **{case: 300 for case in NULL_CASES}}
SEED_START = 11000
MODELS = ("baseline", "mean_only")
DRAWS = 500
SOURCES = [Path(__file__).resolve(), ROOT / "scripts/nonlinear_mean_te.py",
           ROOT / "scripts/envelope_refinement.py", ROOT / "scripts/evaluate_envelope_refinement.py",
           ROOT / "scripts/diagnose_joint_envelope_te.py", ROOT / "scripts/validate_te_baseline.py",
           ROOT / "scripts/envelope_fixture.py", ROOT / "scripts/validate_te_toy.py"]


def gate(failures, n, unavailable):
    interval = wilson(failures, n)
    return interval, ("INVALID" if unavailable else "PASS" if interval[1] <= .05 else
                      "FAIL" if interval[0] > .05 else "INCONCLUSIVE")


def evaluate_fixture(task):
    case, seed, config = task
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    params = copy.deepcopy(config["stage_e_transfer_entropy"]["phase_4"]["ete"])
    evaluation, train, truth, assessed, information, oracle, meta, tr, ev = prepare_fixture(case, seed, config)
    full_network = case not in COMMON_CASES
    requests = [("learned_network", i, j) for i in range(5) for j in range(5) if i != j] if full_network else [("reference_assay", 0, 1)]
    if case == "native_quadratic_edge":
        requests.append(("reference_assay", 0, 1))
    p_matrices = {model: np.full((5, 5), np.nan) for model in MODELS}
    pairs = []
    for scope, src, tgt in requests:
        base = reference_view(case, meta, tr, ev, src, tgt, u_max)[0] if scope == "reference_assay" else meta
        null_seed = 3900000 + seed * 100 + src * 5 + tgt
        oracle_p = None
        if case in COMMON_CASES:
            rng = np.random.default_rng(null_seed + 1)
            draws = oracle["mean"] + oracle["sd"] * rng.normal(size=(params["n_surrogates"], len(evaluation[0])))
            oracle_p = simulated_pair(base, src, tgt, draws, u_max)["p_value"]
        outcomes = {}
        for model in MODELS:
            row = {"case": case, "seed": seed, "model": model, "scope": scope,
                   "source": src, "target": tgt, "source_lag_samples": int(base["history_lags"][src, tgt]),
                   "generating_link": bool(truth[src, tgt]), "available": False}
            try:
                result = (target_bootstrap_pair(base, src, tgt, params, u_max, null_seed) if model == "baseline" else
                          compute_nonlinear_mean_pair(base, train, src, tgt, params, u_max, null_seed,
                                                      native_envelopes=case.startswith("native_")))
                if not np.isfinite(result["p_value"]) or not np.isfinite(result["raw_te"]):
                    raise ValueError("Nonfinite pair statistic")
                row.update(available=True, p_value=result["p_value"], raw_te_nats=result["raw_te"],
                           ete_nats=result["ete"], null_mean_nats=result["null_mean"], null_model=result["model"])
                if oracle_p is not None:
                    row["oracle_p_value"] = oracle_p
                if scope == "learned_network":
                    p_matrices[model][src, tgt] = result["p_value"]
                outcomes[model] = result
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["invalid_reason"] = f"{type(exc).__name__}: {exc}"
            pairs.append(row)
        if len(outcomes) == 2:
            # A validation failure here stops the harness rather than hiding a
            # changed estimand as an unavailable statistical result.
            base_result, new_result = outcomes["baseline"], outcomes["mean_only"]
            if base_result["raw_te"] != new_result["raw_te"]:
                raise RuntimeError("Observed TE changed between methods")
            for old, new in (("order", "ar_order"), ("spectral_radius", "spectral_radius"), ("block_length", "block_length")):
                if base_result["model"][old] != new_result["model"][new]:
                    raise RuntimeError(f"Baseline dynamics changed: {old}")
    networks = []
    if full_network:
        delays = meta["history_lags"]
        for model, p in p_matrices.items():
            detected = rejection_mask(p)
            # Only real generating edges have a structural-delay reference.
            errors = [abs(int(delays[src, tgt]) - 25) for src, tgt in zip(*np.where(truth & assessed))]
            networks.append({"case": case, "seed": seed, "model": model,
                             **score(detected, truth, assessed, p), "p_values": p, "rejection_mask": detected,
                             "true_edge_lag_errors_samples": errors})
    return json_safe({"fixture": {"case": case, "seed": seed, "evaluation_sha256": digest(evaluation),
                                 "training_sha256": digest(train), "metadata": information,
                                 "embedding_delay": meta["embedding_delay"], "k0": meta["k0"]},
                      "pairs": pairs, "networks": networks})


def summarize(records):
    groups, network_groups = {}, {}
    for record in records:
        for row in record["pairs"]:
            key = (row["case"], row["model"], row["scope"], row["source"], row["target"])
            groups.setdefault(key, []).append(row)
        for row in record["networks"]:
            network_groups.setdefault((row["case"], row["model"]), []).append(row)
    pair_summary = []
    for (case, model, scope, src, tgt), rows in sorted(groups.items()):
        valid = [r for r in rows if r["available"]]
        false = sum(r["p_value"] <= .05 for r in valid)
        oracle = [r["oracle_p_value"] for r in valid if "oracle_p_value" in r]
        pair_summary.append({"case": case, "model": model, "scope": scope, "source": src, "target": tgt,
                             "n": len(rows), "available": len(valid), "p_le_05": false,
                             "p_le_0025": sum(r["p_value"] <= .0025 for r in valid),
                             "p_le_05_wilson_95": wilson(false, len(rows)),
                             "oracle_n": len(oracle), "oracle_p_le_05": sum(p <= .05 for p in oracle),
                             "median_ete_nats": float(np.median([r["ete_nats"] for r in valid])) if valid else None,
                             "median_source_lag": float(np.median([r["source_lag_samples"] for r in rows]))})
    network_summary = []
    for (case, model), rows in sorted(network_groups.items()):
        failures = sum(r["false_positives"] > 0 for r in rows)
        invalid = sum(r["invalid_inference_edges"] > 0 for r in rows)
        interval, decision = gate(failures, len(rows), invalid)
        errors = [e for r in rows for e in r["true_edge_lag_errors_samples"]]
        network_summary.append({"case": case, "model": model, "n": len(rows),
                                "exact_graphs": sum(r["exact_graph"] for r in rows),
                                **{k: sum(r[k] for r in rows) for k in
                                   ("true_positives", "true_edges", "false_positives", "invalid_inference_edges")},
                                "invalid_networks": invalid, "any_extra_networks": failures,
                                "any_extra_rate": failures / len(rows), "any_extra_wilson_95": interval,
                                "empty_network_5pct_gate": decision if case in NULL_CASES else None,
                                "median_true_edge_delay_error": float(np.median(errors)) if errors else None})
    total = sum(len(record["pairs"]) for record in records)
    available = sum(row["available"] for record in records for row in record["pairs"])
    return {"networks": network_summary, "pairs": pair_summary,
            "pair_records": total, "available_pair_records": available}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    if config["stage_e_transfer_entropy"]["phase_4"]["ete"]["n_surrogates"] != DRAWS:
        parser.error("Full protocol requires the frozen 500-draw production setting")
    smoke = json.loads((ROOT / "data/simulated/te_nonlinear_mean_smoke/CANDIDATE_FREEZE.json").read_text())
    for source, expected in smoke["research_sha256"].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Candidate differs from smoke freeze: {source}")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"candidate": "nonlinear_mean_only_v1", "case_counts": CASE_COUNTS,
                "seed_start": SEED_START, "training_seed_rule": "100000 + evaluation_seed",
                "n_samples": 1351, "n_surrogates": DRAWS, "models": list(MODELS),
                "production_sha256": file_hashes(PRODUCTION), "research_sha256": file_hashes(SOURCES),
                "smoke_freeze": smoke, "ridge_alpha": RIDGE_ALPHA,
                "network_scope": "All 20 edges with learned histories for every non-common-cause case.",
                "reference_assays": "Common-cause controls and a separate native-quadratic lag-25 assay; never mixed into learned-graph scores.",
                "null_gate": "Per family, any false network Wilson 95% upper<=.05 PASS; lower>.05 FAIL; otherwise INCONCLUSIVE; any missing inference INVALID.",
                "common_cause_scope": "Raw pair alpha=.05 with Wilson interval and exact target-law comparator; not a network false-edge gate.",
                "stop": "Complete the entire frozen run, retain failures, no retuning or silent fallback; assess production readiness only after all results.",
                "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                            "workers": args.workers, "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                            "omp_threads": os.environ.get("OMP_NUM_THREADS")}}
    (args.output / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n")
    tasks = [(case, seed, config) for case, count in CASE_COUNTS.items() for seed in range(SEED_START, SEED_START + count)]
    started = time.monotonic()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "records.jsonl").open("w") as stream:
        for record in pool.map(evaluate_fixture, tasks):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            if len(records) % 20 == 0 or len(records) == len(tasks):
                print(f"{len(records)}/{len(tasks)} fixtures · {record['fixture']['case']} · {time.monotonic()-started:.1f}s", flush=True)
    if file_hashes(PRODUCTION) != protocol["production_sha256"] or file_hashes(SOURCES) != protocol["research_sha256"]:
        raise RuntimeError("Frozen source changed during full evaluation")
    report = {"protocol": protocol, "full_simulation_run": True, "production_unchanged": True,
              "candidate_unchanged": True, "fixture_count": len(records), "summary": summarize(records),
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "RESULTS.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")
    print(args.output / "RESULTS.json", flush=True)


if __name__ == "__main__":
    main()
