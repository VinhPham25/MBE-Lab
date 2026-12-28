"""Frozen, bounded NG-free TE validation; selected pairs, never network certification.

The continuous path is prepared before the frozen method-3 comparator invokes NG.
No new data-derived null is proposed: method-3 draws remain a misspecification
diagnostic, separately from exact conditional/marginal target-law controls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import platform
from pathlib import Path
import tarfile
import time

import numpy as np
import scipy
import yaml

from continuous_joint_te import estimator_inputs, ksg_cmi, pair_inputs, prepare_continuous
from diagnose_joint_envelope_te import PRODUCTION, ROOT, digest, file_hashes, fixture, prepare
from envelope_refinement import CONTROL_CASES, control_fixture, simulated_pair
from evaluate_envelope_refinement import get_p4, pair_assays, reference_view
from nonlinear_mean_te import _simulate_fit, fit_nonlinear_mean
from pilot_continuous_joint_te import oracle_logs
from validate_te_toy import json_safe

MODES = ("full", "pca2", "pca3")
ENDPOINTS = ("scalar_future", "embedded_target")
NATIVE_CASES = (*CONTROL_CASES[:4], "native_envelope_edge", "native_envelope_null")
RAW_CASES = ("one_edge", "common_driver", "chain", "nonlinear_one_edge",
             "pca_common_driver", "envelope_modulated_edge", "independent_white",
             "independent_ar", "independent_slow_ar")
SENSITIVITY_CASES = ("native_nonlinear_common", "native_variance_common", "native_envelope_edge")
DRAWS = 39
SOURCES = sorted(set(PRODUCTION + [Path(__file__).resolve()] + [
    ROOT / "scripts" / name for name in (
        "continuous_joint_te.py", "nonlinear_mean_te.py", "envelope_refinement.py",
        "evaluate_envelope_refinement.py", "diagnose_joint_envelope_te.py",
        "validate_te_baseline.py", "validate_te_toy.py", "envelope_fixture.py",
        "pilot_continuous_joint_te.py", "summarize_continuous_joint_validation.py",
        "test_te_continuous_validation.py",
    )] + [ROOT / "docs/TE_CONTINUOUS_JOINT_VALIDATION_PROTOCOL.md"]))


def task_specs(smoke=False):
    if smoke:
        return [(case, 12991 + i, 1351) for i, case in enumerate(
            ("native_envelope_edge", "native_variance_common", "one_edge", "pca_common_driver"))]
    return ([(case, seed, 1351) for case in NATIVE_CASES for seed in range(13000, 13020)]
            + [(case, seed, 1351) for case in RAW_CASES for seed in range(13000, 13010)]
            + [(case, seed, length) for case in SENSITIVITY_CASES
               for length in (675, 2702) for seed in range(14000, 14010)])


def continuous_inference(pair, mode, log_draws, *, scalar_future, seed):
    """Atomically mark each null available only after every draw succeeds."""
    result = {"available": False, "nulls": {}}
    try:
        x, y, z = estimator_inputs(pair, mode, scalar_future=scalar_future)
        result["observed"] = ksg_cmi(x, y, z, theiler=pair["prepared"]["theiler"],
                                     times=pair["times"], seed=seed)
        observed = result["observed"]["cmi_nats"]
        if not np.isfinite(observed):
            raise ValueError("Nonfinite observed CMI")
        result["available"] = True
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["invalid_reason"] = str(exc)
        return result
    for name, draws in log_draws.items():
        null = {"available": False}
        result["nulls"][name] = null
        try:
            if draws is None or len(draws) < 1:
                raise ValueError("No target-law draws")
            distribution = []
            for i, draw in enumerate(draws):
                sx, sy, sz = estimator_inputs(pair, mode, target_envelope=np.exp(draw),
                                              scalar_future=scalar_future)
                distribution.append(ksg_cmi(sx, sy, sz, theiler=pair["prepared"]["theiler"],
                                            times=pair["times"], seed=seed + i + 1)["cmi_nats"])
            if not np.isfinite(distribution).all():
                raise ValueError("Nonfinite surrogate CMI")
            null.update(available=True, distribution_nats=distribution,
                        mean_nats=float(np.mean(distribution)),
                        p_value=(1 + int(np.count_nonzero(np.asarray(distribution) >= observed)))
                                / (len(distribution) + 1))
        except (ValueError, np.linalg.LinAlgError) as exc:
            null["invalid_reason"] = str(exc)
    return result


def symbolic_inference(base, src, tgt, draws, u_max):
    try:
        if draws is None:
            raise ValueError("No target-law draws")
        return {"available": True, **simulated_pair(base, src, tgt, draws, u_max)}
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"available": False, "invalid_reason": str(exc)}


def task(arguments):
    case, seed, length, config, draw_count = arguments
    native = case.startswith("native_")
    if case in CONTROL_CASES:
        data, truth, _, metadata, oracle = control_fixture(case, seed, length)
        training = control_fixture(case, 100000 + seed, length)[0]
    else:
        data, truth, _, metadata = fixture(case, seed, length)
        training = fixture(case, 100000 + seed, length)[0]
        oracle = None
    continuous = prepare_continuous(data, training, config, get_p4(), native=native)
    # Everything above bypasses NG. Everything below that fits NG is comparator-only.
    meta, tr, ev = prepare("native_envelope_control" if case in CONTROL_CASES else case,
                           training, data, config, get_p4())
    np.testing.assert_array_equal(continuous["history_lags"], meta["history_lags"])
    np.testing.assert_array_equal(continuous["amplitudes"], meta["amplitudes"])
    if continuous["tau"] != meta["embedding_delay"]:
        raise RuntimeError("Comparator pre-NG embedding mismatch")
    rows = []
    for src, tgt in pair_assays(case):
        base, history_mode = reference_view(case, meta, tr, ev, src, tgt, continuous["u_max"])
        pair = pair_inputs(continuous, src, tgt, lags=base["history_lags"])
        null_seed = 6100000 + seed * 100 + src * 5 + tgt
        nulls = {}
        fit_error = None
        try:
            fit = fit_nonlinear_mean(base, training, src, tgt, continuous["u_max"],
                                     native_envelopes=native)
            nulls["method3_fitted"] = _simulate_fit(base, fit, tgt, draw_count, null_seed)
        except (ValueError, np.linalg.LinAlgError) as exc:
            nulls["method3_fitted"] = None
            fit_error = str(exc)
        if native:
            nulls["known_target_law"] = oracle_logs(case, oracle, draw_count, length, null_seed + 1)
        row = {"source": src, "target": tgt, "raw_graph_edge": bool(truth[src, tgt]),
               "history_mode": history_mode, "source_lag": int(base["history_lags"][src, tgt]),
               "embedding_tau": continuous["tau"], "theiler": continuous["theiler"],
               "aligned_rows": len(pair["times"]), "conditioner_rank": pair["pca"]["rank"],
               "retained_target_coordinates": pair["keep_target"], "fit_error": fit_error,
               "method3": {}, "continuous": {}}
        for name, draws in nulls.items():
            row["method3"][name] = symbolic_inference(base, src, tgt, draws, continuous["u_max"])
        for mode in MODES:
            primary = continuous_inference(pair, mode, nulls, scalar_future=True, seed=null_seed)
            # tau=1 removes overlapping target coordinates, making endpoints identical.
            ablation = (copy.deepcopy(primary) if pair["y"].shape[1] == 1 else
                        continuous_inference(pair, mode, nulls, scalar_future=False, seed=null_seed))
            row["continuous"][mode] = {"scalar_future": primary, "embedded_target": ablation}
        rows.append(row)
    return json_safe({"case": case, "seed": seed, "n_samples": length,
                      "training_seed": 100000 + seed, "training_sha256": digest(training),
                      "evaluation_sha256": digest(data), "fixture_metadata": metadata, "pairs": rows})


def gaussian_sensitivity(smoke=False):
    """Known Gaussian information, independent nuisance coordinates, matched dimensions.

    This isolates density-estimation bias; it is not an envelope or null calibration.
    """
    records = []
    for seed in range(15991, 15993) if smoke else range(15000, 15020):
        for length in (675, 1351, 2702):
            n = length - 301
            rng = np.random.default_rng(seed * 10 + length)
            x = rng.normal(size=(n, 2))
            y = .8 * x[:, :1] + .5 * rng.normal(size=(n, 1))
            extra_y = rng.normal(size=(n, 1))
            own = rng.normal(size=(n, 2))
            nuisance = rng.normal(size=(n, 6))
            for mode, dimension in (("full", 6), ("pca2", 2), ("pca3", 3)):
                for endpoint in ENDPOINTS:
                    result = ksg_cmi(x, y if endpoint == "scalar_future" else
                                     np.column_stack([y, extra_y]),
                                     np.column_stack([own, nuisance[:, :dimension]]),
                                     theiler=25, seed=seed)
                    records.append({"seed": seed, "window_samples": length, "mode": mode,
                                    "endpoint": endpoint, "population_nats": .5 * np.log(3.56),
                                    **result})
    return records


def freeze(output, config, workers, smoke):
    """Create immutable provenance before any evaluation fixture is sampled."""
    output.mkdir(parents=True, exist_ok=False)
    specs = task_specs(smoke)
    protocol = {
        "phase": "smoke" if smoke else "frozen_validation", "tasks": specs,
        "n_windows": len(specs), "draws": 7 if smoke else DRAWS,
        "alpha": .05, "primary": "scalar_future/full", "ablation": "embedded_target",
        "modes": MODES, "k": 4, "training_seed": "100000 + evaluation seed",
        "theiler": "max(25, 2 * max training 1/e delay, embedding span)",
        "nulls": ["method3_fitted (diagnostic)", "known_target_law (six native controls)"],
        "inference_scope": "Selected raw-pair tests; no BH/network calibration claim",
        "null_gate": "Wilson upper<=.05 PASS; lower>.05 FAIL; else INCONCLUSIVE; missing INVALID",
        "size_design": "675/1351/2702 samples; lengths use same seed labels but are not nested paths",
        "gaussian_design": "20 seeds 15000:15019, 3 lengths, 11/12 full joint dimensions; known CMI",
        "non_goals": "No new fitted null, production switch, preprocessing or cohort validation",
        "config_sha256": digest(np.frombuffer((ROOT / "config.yaml").read_bytes(), dtype=np.uint8)),
        "source_sha256": file_hashes(SOURCES), "production_sha256": file_hashes(PRODUCTION),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "workers": workers},
    }
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    (output / "PROTOCOL.json").write_text(json.dumps(json_safe(protocol), indent=2) + "\n")
    with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in SOURCES:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    plan = freeze(args.output, config, args.workers, args.smoke)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "records.jsonl").open("w") as stream:
        tasks = [(*spec, config, plan["draws"]) for spec in task_specs(args.smoke)]
        for i, record in enumerate(pool.map(task, tasks), 1):
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"{i}/{len(tasks)} {record['case']} n={record['n_samples']} seed={record['seed']} "
                  f"({time.monotonic()-started:.1f}s)", flush=True)
    gaussian = gaussian_sensitivity(args.smoke)
    (args.output / "gaussian_sensitivity.json").write_text(json.dumps(json_safe(gaussian)) + "\n")
    unchanged = file_hashes(SOURCES) == plan["source_sha256"]
    production_unchanged = file_hashes(PRODUCTION) == plan["production_sha256"]
    if not unchanged or not production_unchanged:
        raise RuntimeError("Source changed during validation")
    validation = {"source_unchanged": unchanged, "production_unchanged": production_unchanged,
                  "completed_windows": len(tasks), "elapsed_seconds": time.monotonic() - started,
                  "artifact_sha256": {name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                      for name in ("PROTOCOL.json", "records.jsonl", "gaussian_sensitivity.json", "source_snapshot.tar.gz")}}
    (args.output / "VALIDATION.json").write_text(json.dumps(validation, indent=2) + "\n")
    from summarize_continuous_joint_validation import write_report
    write_report(args.output)


if __name__ == "__main__":
    main()
