"""Post-evaluation model checks on the frozen candidate, without parameter changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import yaml

from diagnose_joint_envelope_te import ROOT, PRODUCTION, acf, file_hashes, reduced_fit, simulate_reduced
from envelope_refinement import adaptive_simulation, fit_mean, raw_logs, variance_fit
from evaluate_envelope_refinement import prepare_fixture, reference_view
from validate_te_toy import json_safe

CASES = ("independent_ar", "independent_slow_ar", "native_arch_null", "native_long_memory_null",
         "native_nonlinear_common", "native_variance_common", "envelope_modulated_edge")


def inspect_task(task):
    case, seed, config = task
    evaluation, train, truth, assessed, info, oracle, meta, train_vectors, test_vectors = prepare_fixture(case, seed, config)
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    meta, _ = reference_view(case, meta, train_vectors, test_vectors, 0, 1, u_max)
    logs = raw_logs(evaluation, case.startswith("native_"))
    baseline = reduced_fit(meta, 0, 1, u_max)
    seed_null = 1900000 + seed * 100 + 1
    simulated_base = simulate_reduced(meta, 1, baseline, 100, seed_null)
    t = baseline["t"]
    observed = meta["log_envelopes"][1, t]
    result = {"case": case, "seed": seed, "baseline_residual_acf1": float(acf(baseline["residual"], 1)[0]),
              "baseline_squared_residual_acf1": float(acf(baseline["residual"] ** 2, 1)[0]),
              "baseline_residual_acf25": float(acf(baseline["residual"], 25)[0]), "candidate_available": False}

    def checks(simulated):
        generated = simulated[:, t]
        output = {}
        for name, obs, draws in (("target_acf1", acf(observed, 1)[0], acf(generated, 1)),
                                 ("target_acf25", acf(observed, 25)[0], acf(generated, 25)),
                                 ("target_variance", np.var(observed), np.var(generated, axis=1))):
            lo, hi = np.quantile(draws, [.025, .975])
            output[name] = {"observed": float(obs), "bootstrap_95_interval": [float(lo), float(hi)],
                            "outside": bool(obs < lo or obs > hi)}
        return output
    result["baseline_checks"] = checks(simulated_base)
    try:
        simulated, diagnostics = adaptive_simulation(meta, logs, 0, 1, u_max, 100, seed_null)
        normalized = (simulated - meta["log_envelope_mean"][1]) / meta["log_envelope_std"][1]
        candidate = fit_mean(logs, meta, 0, 1, u_max)
        _, _, external_variance = variance_fit(candidate["features"], candidate["residual"])
        w = candidate["residual"] / np.sqrt(external_variance)
        innovation = w[1:] / np.sqrt(diagnostics["arch_omega"] + diagnostics["arch_alpha"] * w[:-1] ** 2)
        result.update(candidate_available=True, candidate_innovation_acf1=float(acf(innovation, 1)[0]),
                      candidate_squared_innovation_acf1=float(acf(innovation ** 2, 1)[0]),
                      candidate_innovation_acf25=float(acf(innovation, 25)[0]),
                      candidate_checks=checks(normalized), candidate_model=diagnostics)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["candidate_invalid_reason"] = str(exc)
    return json_safe(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    parent = json.loads((args.evaluation / "RESULTS.json").read_text())
    protocol = parent["protocol"]
    if file_hashes(PRODUCTION) != protocol["production_sha256"]:
        raise ValueError("Production differs from frozen evaluation")
    for path, expected in protocol["research_sha256"].items():
        if file_hashes([ROOT / path])[path] != expected:
            raise ValueError("Candidate differs from frozen evaluation")
    directory = args.evaluation / "model_checks"
    directory.mkdir(exist_ok=False)
    plan = {"post_evaluation_diagnostic": True, "parent_protocol": "../PROTOCOL.json",
            "seeds": protocol["seeds"], "cases": list(CASES), "n_draws": 100,
            "source_sha256": file_hashes([Path(__file__).resolve()]),
            "scope": "Model summaries only; not edge p-values or calibrated goodness-of-fit gates."}
    (directory / "PROTOCOL.json").write_text(json.dumps(plan, indent=2) + "\n")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    tasks = [(case, seed, config) for case in CASES for seed in protocol["seeds"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(inspect_task, tasks))
    summary = []
    for case in CASES:
        rows = [r for r in records if r["case"] == case]
        valid = [r for r in rows if r["candidate_available"]]
        fields = ("baseline_residual_acf1", "baseline_squared_residual_acf1", "baseline_residual_acf25",
                  "candidate_innovation_acf1", "candidate_squared_innovation_acf1", "candidate_innovation_acf25")
        medians = {key: float(np.median([r[key] for r in rows if key in r])) for key in fields
                   if any(key in r for r in rows)}
        outside = {}
        for model, group in (("baseline", rows), ("candidate", valid)):
            outside[model] = {key: sum(r[model + "_checks"][key]["outside"] for r in group)
                              for key in ("target_acf1", "target_acf25", "target_variance")}
        summary.append({"case": case, "n": len(rows), "candidate_available": len(valid),
                        "medians": medians, "outside_intervals": outside})
    report = {"protocol": plan, "summary": summary, "records": records}
    (directory / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n")
    print(directory / "RESULTS.json")


if __name__ == "__main__":
    main()
