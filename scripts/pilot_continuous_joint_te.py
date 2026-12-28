"""Focused NG-free pilot: 55 windows, 70 selected pairs, no graph certification.

Compare joint continuous full/PCA2/PCA3 conditional information with method 3.
Reuse its fitted-null target draws and, where known, exact target-law controls.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import yaml

from continuous_joint_te import estimator_inputs, ksg_cmi, pair_inputs, prepare_continuous, separate_conditioning_counterexample
from diagnose_joint_envelope_te import ROOT, PRODUCTION, digest, file_hashes
from envelope_refinement import simulated_pair
from evaluate_envelope_refinement import get_p4, prepare_fixture, reference_view
from nonlinear_mean_te import _simulate_fit, fit_nonlinear_mean
from validate_te_toy import json_safe

CASES = ("native_observed_common", "native_nonlinear_common", "native_variance_common",
         "native_envelope_edge", "native_envelope_null", "native_quadratic_edge",
         "one_edge", "chain", "nonlinear_one_edge", "pca_common_driver", "independent_slow_ar")
SEEDS = tuple(range(12000, 12005))
MODES = ("full", "pca2", "pca3")
DRAWS = 39
SOURCES = [Path(__file__).resolve(), ROOT / "scripts/continuous_joint_te.py", ROOT / "scripts/nonlinear_mean_te.py",
           ROOT / "scripts/envelope_refinement.py", ROOT / "scripts/evaluate_envelope_refinement.py",
           ROOT / "scripts/diagnose_joint_envelope_te.py", ROOT / "scripts/validate_te_baseline.py",
           ROOT / "scripts/envelope_fixture.py", ROOT / "scripts/validate_te_toy.py"]


def oracle_logs(case, oracle, count, length, seed):
    rng = np.random.default_rng(seed)
    if case in CASES[:3]:
        return oracle["mean"] + oracle["sd"] * rng.normal(size=(count, length))
    if case == "native_envelope_null":
        return .15 * rng.normal(size=(count, length))
    if case == "native_envelope_edge":
        return np.sqrt(.24 ** 2 + .15 ** 2) * rng.normal(size=(count, length))
    if case == "native_quadratic_edge":
        g, e = rng.normal(size=(2, count, length))
        return .3 * (.8 * (g ** 2 - 1) + .5 * e)
    return None


def task(arguments):
    case, seed, config = arguments
    data, training, _, _, _, oracle, meta, tr, ev = prepare_fixture(case, seed, config)
    continuous = prepare_continuous(data, training, config, get_p4(), native=case.startswith("native_"))
    np.testing.assert_array_equal(continuous["history_lags"], meta["history_lags"])
    np.testing.assert_array_equal(continuous["amplitudes"], meta["amplitudes"])
    if continuous["tau"] != meta["embedding_delay"]:
        raise RuntimeError("Pre-NG histories do not match")
    pairs = [(0, 1), (1, 2), (0, 2)] if case == "chain" else [(0, 1), (1, 0)] if case == "pca_common_driver" else [(0, 1)]
    records = []
    for src, tgt in pairs:
        base, history_mode = reference_view(case, meta, tr, ev, src, tgt, continuous["u_max"])
        pair = pair_inputs(continuous, src, tgt, lags=base["history_lags"])
        null_seed = 4900000 + seed * 100 + src * 5 + tgt
        fit = fit_nonlinear_mean(base, training, src, tgt, continuous["u_max"], native_envelopes=case.startswith("native_"))
        fitted_draws = _simulate_fit(base, fit, tgt, DRAWS, null_seed)
        exact_draws = oracle_logs(case, oracle, DRAWS, data.shape[1], null_seed + 1)
        symbolic = simulated_pair(base, src, tgt, fitted_draws, continuous["u_max"])
        symbolic_record = {"raw_te_nats": symbolic["raw_te"], "method3_p_value": symbolic["p_value"]}
        if exact_draws is not None:
            symbolic_record["oracle_p_value"] = simulated_pair(base, src, tgt, exact_draws, continuous["u_max"])["p_value"]
        row = {"case": case, "seed": seed, "source": src, "target": tgt,
               "history_mode": history_mode, "source_lag": int(base["history_lags"][src, tgt]),
               "theiler": continuous["theiler"], "embedding_tau": continuous["tau"],
               "target_coordinates_retained": pair["keep_target"], "symbolic_method3": symbolic_record,
               "continuous": {}}
        for mode in MODES:
            value = {"available": False}
            try:
                x, y, z = estimator_inputs(pair, mode)
                observed = ksg_cmi(x, y, z, theiler=continuous["theiler"], times=pair["times"], seed=null_seed)
                value.update(available=True, observed=observed)
                for name, draws in (("method3", fitted_draws), ("oracle", exact_draws)):
                    if draws is None:
                        continue
                    distribution = []
                    for i, draw in enumerate(draws):
                        sx, sy, sz = estimator_inputs(pair, mode, target_envelope=np.exp(draw))
                        distribution.append(ksg_cmi(sx, sy, sz, theiler=continuous["theiler"],
                                                    times=pair["times"], seed=null_seed + i + 1)["cmi_nats"])
                    value[name + "_p_value"] = (1 + int(np.count_nonzero(np.asarray(distribution) >= observed["cmi_nats"]))) / (DRAWS + 1)
                    value[name + "_null_mean_nats"] = float(np.mean(distribution))
                    value[name + "_null_distribution"] = distribution
                if mode == "full":
                    value["no_temporal_exclusion_cmi_nats"] = ksg_cmi(x, y, z, seed=null_seed)["cmi_nats"]
                    sx, sy, sz = estimator_inputs(pair, mode, scalar_future=True)
                    value["scalar_future_cmi_nats"] = ksg_cmi(sx, sy, sz, theiler=continuous["theiler"],
                                                            times=pair["times"], seed=null_seed)["cmi_nats"]
            except (ValueError, np.linalg.LinAlgError) as exc:
                value.update(available=False, invalid_reason=str(exc))
            row["continuous"][mode] = value
        records.append(row)
    return json_safe({"fixture": {"case": case, "seed": seed, "evaluation_sha256": digest(data),
                                 "training_sha256": digest(training), "pure_path_bypasses_ng": True}, "pairs": records})


def summarize(records):
    grouped = {}
    for record in records:
        for row in record["pairs"]:
            grouped.setdefault((row["case"], row["source"], row["target"]), []).append(row)
    summary = []
    for (case, src, tgt), rows in grouped.items():
        modes = {}
        for mode in MODES:
            valid = [r["continuous"][mode] for r in rows if r["continuous"][mode]["available"]]
            modes[mode] = {"available": len(valid), "n": len(rows),
                           "median_cmi_nats": float(np.median([v["observed"]["cmi_nats"] for v in valid])) if valid else None,
                           "method3_p_le_05": sum(v["method3_p_value"] <= .05 for v in valid),
                           "oracle_n": sum("oracle_p_value" in v for v in valid),
                           "oracle_p_le_05": sum(v.get("oracle_p_value", 1) <= .05 for v in valid)}
        summary.append({"case": case, "source": src, "target": tgt, "n": len(rows),
                        "symbolic_method3_p_le_05": sum(r["symbolic_method3"]["method3_p_value"] <= .05 for r in rows),
                        "symbolic_oracle_p_le_05": sum(r["symbolic_method3"].get("oracle_p_value", 1) <= .05 for r in rows),
                        "modes": modes})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    plan = {"scope": "Focused pilot, not full network/calibration validation", "cases": list(CASES),
            "seeds": list(SEEDS), "n_samples": 1351, "training_seed_rule": "100000 + evaluation_seed",
            "modes": list(MODES), "n_null_draws": DRAWS, "k": 4,
            "temporal_exclusion": "max(25, 2*maximum training 1/e autocorrelation delay, embedding span)",
            "endpoint": "Same continuous target/source/own-past embeddings before NG; target coordinates already in own past removed exactly.",
            "full_mode": "All nonconstant conditioner directions, train-whitened; no PCA truncation.",
            "pca_modes": "First two or three training PCA directions, whitened; no score quantization.",
            "nulls": "Shared method-3 target draws; exact conditional/marginal target-law draws on six native controls.",
            "limits": "Five realizations per case, min p=.025, raw pair tests only; no graph or calibration claims, no hyperparameter tuning.",
            "production_sha256": file_hashes(PRODUCTION), "research_sha256": file_hashes(SOURCES),
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "workers": args.workers}}
    (args.output / "PROTOCOL.json").write_text(json.dumps(plan, indent=2) + "\n")
    started = time.monotonic()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.output / "records.jsonl").open("w") as stream:
        for record in pool.map(task, [(case, seed, config) for case in CASES for seed in SEEDS]):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"{len(records)}/55 {record['fixture']['case']} seed={record['fixture']['seed']} ({time.monotonic()-started:.1f}s)", flush=True)
    if file_hashes(PRODUCTION) != plan["production_sha256"] or file_hashes(SOURCES) != plan["research_sha256"]:
        raise RuntimeError("Source changed during pilot")
    report = {"protocol": plan, "production_unchanged": True, "summary": summarize(records),
              "separate_conditioning_counterexample": separate_conditioning_counterexample(),
              "elapsed_seconds": time.monotonic() - started}
    (args.output / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "RESULTS.json")


if __name__ == "__main__":
    main()
