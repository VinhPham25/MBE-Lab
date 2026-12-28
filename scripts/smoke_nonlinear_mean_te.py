"""Fixed, small smoke checks only; no cohort/full-network/calibration options.

Eight single-realization fixtures plus two prior-failure replays, 12 selected
pairs, 99 draws per method. Do not interpret smoke p-values as validation of
network error rates or statistical power.
"""
import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import yaml

from diagnose_joint_envelope_te import PRODUCTION, ROOT, digest, file_hashes
from envelope_refinement import simulated_pair
from evaluate_envelope_refinement import prepare_fixture, reference_view
from joint_history_te import target_bootstrap_pair
from nonlinear_mean_te import _baseline_fit, compute_nonlinear_mean_pair, fit_nonlinear_mean
from validate_te_toy import json_safe

CASES = ("native_nonlinear_common", "native_observed_common", "native_variance_common",
         "native_envelope_edge", "one_edge", "chain", "envelope_modulated_edge", "independent_slow_ar")
SMOKE_SEED = 10001
DRAWS = 99


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / "scripts/nonlinear_mean_te.py", Path(__file__).resolve(),
               ROOT / "scripts/envelope_refinement.py", ROOT / "scripts/evaluate_envelope_refinement.py",
               ROOT / "scripts/diagnose_joint_envelope_te.py", ROOT / "scripts/validate_te_baseline.py",
               ROOT / "scripts/envelope_fixture.py", ROOT / "scripts/validate_te_toy.py"]
    plan = {"candidate": "nonlinear_mean_only_v1", "scope": "logic and smoke tests ONLY; no full simulation",
            "cases": list(CASES), "smoke_seed": SMOKE_SEED, "prior_failure_replay_seeds": [9005, 9013],
            "n_draws": DRAWS, "training_seed_rule": "100000 + input seed", "n_samples": 1351,
            "production_sha256": file_hashes(PRODUCTION), "research_sha256": file_hashes(sources),
            "unchanged": ["PCA conditioner symbols", "NG codebook", "selected histories", "baseline AR coefficients", "cube-root residual blocks"],
            "changed": "Z-only quadratic correction to the conditional target mean; fixed-design residual df accounts for added fitting",
            "acceptance": "Finite estimates; exact observed-statistic/AR/block parity; no input mutation or fallback. P-values descriptive only.",
            "limits": "One new realization per scenario; old failures are replay diagnostics. No network decisions, power claims, or calibration certification."}
    (args.output / "PROTOCOL.json").write_text(json.dumps(plan, indent=2) + "\n")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    params = copy.deepcopy(config["stage_e_transfer_entropy"]["phase_4"]["ete"])
    params["n_surrogates"] = DRAWS
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    tasks = [(case, SMOKE_SEED, "single_fixture_smoke") for case in CASES]
    tasks += [("envelope_modulated_edge", seed, "prior_failure_replay") for seed in (9005, 9013)]
    records, fixtures = [], []
    for case, seed, role in tasks:
        evaluation, train, _, _, _, oracle, meta, tr, ev = prepare_fixture(case, seed, config)
        fixtures.append({"case": case, "seed": seed, "role": role,
                         "evaluation_sha256": digest(evaluation), "training_sha256": digest(train)})
        pairs = [(0, 1), (1, 2), (0, 2)] if case == "chain" else [(0, 1)]
        for src, tgt in pairs:
            base, history_mode = reference_view(case, meta, tr, ev, src, tgt, u_max)
            before = pickle.dumps(base)
            null_seed = 2900000 + seed * 100 + src * 5 + tgt
            row = {"case": case, "seed": seed, "role": role, "source": src, "target": tgt,
                   "history_mode": history_mode, "available": False}
            try:
                baseline = target_bootstrap_pair(base, src, tgt, params, u_max, null_seed)
                candidate = compute_nonlinear_mean_pair(base, train, src, tgt, params, u_max, null_seed,
                                                        native_envelopes=case.startswith("native_"))
                assert candidate["raw_te"] == baseline["raw_te"], "Observed statistic changed"
                assert candidate["model"]["ar_order"] == baseline["model"]["order"], "AR order changed"
                assert candidate["model"]["spectral_radius"] == baseline["model"]["spectral_radius"], "AR dynamics changed"
                assert candidate["model"]["block_length"] == baseline["model"]["block_length"], "Residual block length changed"
                assert pickle.dumps(base) == before, "Input metadata mutated"
                assert not candidate["fallback"], "Unexpected fallback"
                row.update(available=True, raw_te_nats=candidate["raw_te"],
                           baseline_p_value=baseline["p_value"], candidate_p_value=candidate["p_value"],
                           baseline_ete_nats=baseline["ete"], candidate_ete_nats=candidate["ete"],
                           invariants_pass=True, model=candidate["model"])
                if oracle is not None and case in CASES[:3]:
                    fit = fit_nonlinear_mean(base, train, src, tgt, u_max, native_envelopes=True)
                    linear = _baseline_fit(base, src, tgt, u_max)
                    mu, sd = base["log_envelope_mean"][tgt], base["log_envelope_std"][tgt]
                    truth = oracle["mean"][fit["t"]]
                    row["baseline_mean_mse"] = float(np.mean((linear["baseline_mean"] * sd + mu - truth) ** 2))
                    row["candidate_mean_mse"] = float(np.mean((fit["conditional_mean"] * sd + mu - truth) ** 2))
                    rng = np.random.default_rng(null_seed + 1)
                    draws = oracle["mean"] + oracle["sd"] * rng.normal(size=(DRAWS, len(evaluation[0])))
                    row["oracle_p_value"] = simulated_pair(base, src, tgt, draws, u_max)["p_value"]
            except (ValueError, AssertionError, np.linalg.LinAlgError) as exc:
                row["invalid_reason"] = str(exc)
            records.append(row)
            print(f"{case} seed={seed} {src}→{tgt}: {'OK' if row['available'] else row['invalid_reason']}", flush=True)
    if file_hashes(PRODUCTION) != plan["production_sha256"] or file_hashes(sources) != plan["research_sha256"]:
        raise RuntimeError("Source changed during smoke checks")
    report = {"protocol": plan, "production_unchanged": True, "candidate_unchanged_during_smoke": True,
              "full_simulation_run": False, "fixture_count": len(fixtures), "pair_count": len(records),
              "available_pairs": sum(r["available"] for r in records), "fixtures": fixtures, "records": records}
    (args.output / "RESULTS.json").write_text(json.dumps(json_safe(report), indent=2) + "\n")
    (args.output / "CANDIDATE_FREEZE.json").write_text(json.dumps({"candidate": plan["candidate"],
        "research_sha256": plan["research_sha256"], "status": "SMOKE_ONLY_NOT_VALIDATED_FOR_PRODUCTION",
        "full_simulation_run": False}, indent=2) + "\n")
    print(args.output / "RESULTS.json")
    if report["available_pairs"] != report["pair_count"]:
        raise SystemExit("Smoke checks found a failure; do not promote this candidate")


if __name__ == "__main__":
    main()
