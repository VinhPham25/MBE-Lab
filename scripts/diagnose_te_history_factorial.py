"""Post-hoc crossed-lag attribution on a completed diagnostic cohort.

This changes no estimator. Its protocol declares that the crossed controls were
chosen after inspecting the main diagnostics, so they are not a new held-out test.
"""
import argparse
import copy
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

from diagnose_joint_envelope_te import (
    PRODUCTION, ROOT, TE, digest, file_hashes, fixture, pair_view, prepare,
    reference_lags, summarize, target_bootstrap_pair,
)
from validate_te_toy import json_safe, load_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    main_result = json.loads((args.directory / "RESULTS.json").read_text())
    baseline = [json.loads(line) for line in (args.directory / "pairs.jsonl").read_text().splitlines()]
    protocol = main_result["protocol"]
    frozen = file_hashes(PRODUCTION)
    if frozen != protocol["production_sha256"]:
        raise ValueError("Production differs from the main cohort")
    crossed = args.directory / "history_factorial"
    crossed.mkdir(exist_ok=False)
    plan = {"post_hoc": True, "parent_protocol": "../PROTOCOL.json", "seeds": protocol["seeds"],
            "cases": ["pca_common_driver", "nonlinear_one_edge", "envelope_modulated_edge"],
            "regimes": ["generating_source_learned_Z", "learned_source_generating_Z"],
            "n_surrogates": protocol["n_surrogates"], "production_sha256": frozen,
            "source_sha256": file_hashes([Path(__file__).resolve(), ROOT / "scripts/diagnose_joint_envelope_te.py"]),
            "interpretation": "Source lag changes the tested time relation. Forcing lag 25 cannot establish that lag-1 envelope dependence is false."}
    (crossed / "PROTOCOL.json").write_text(json.dumps(plan, indent=2) + "\n")
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(ROOT / "code"))
    from utils import configure_pyswarms_logging
    configure_pyswarms_logging()
    p4 = load_module("factorial_p4", TE / "phase_4/14_amplitude_dste.py")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    params = copy.deepcopy(config["stage_e_transfer_entropy"]["phase_4"]["ete"])
    params["n_surrogates"] = protocol["n_surrogates"]
    u_max = config["stage_e_transfer_entropy"]["signal"]["u_max"]
    records = []
    with (crossed / "pairs.jsonl").open("w") as stream:
        for case in plan["cases"]:
            for seed in protocol["seeds"]:
                evaluation = fixture(case, seed, protocol["n_samples_per_window"])[0]
                train = fixture(case, 100000 + seed, protocol["n_samples_per_window"])[0]
                saved = next(r for r in main_result["fixtures"] if r["case"] == case and r["seed"] == seed)
                if digest(evaluation) != saved["evaluation_sha256"] or digest(train) != saved["training_sha256"]:
                    raise ValueError("Crossed controls must use identical frozen arrays")
                meta, train_vectors, test_vectors = prepare(case, train, evaluation, config, p4)
                pairs = [(0, 1), (1, 0)] if case == "pca_common_driver" else [(0, 1)]
                for src, tgt in pairs:
                    for regime in plan["regimes"]:
                        lags = meta["history_lags"].copy()
                        reference = reference_lags(case, lags)
                        if regime == "generating_source_learned_Z":
                            lags[src, tgt] = reference[src, tgt]
                        else:
                            for region in range(5):
                                if region not in (src, tgt):
                                    lags[region, tgt] = reference[region, tgt]
                        view, _, _ = pair_view(meta, train_vectors, test_vectors, src, tgt, lags, u_max)
                        row = {"case": case, "seed": seed, "regime": regime, "source": src, "target": tgt,
                               "source_lag_samples": int(lags[src, tgt]), "available": False}
                        try:
                            result = target_bootstrap_pair(view, src, tgt, params, u_max,
                                                           900000 + seed * 100 + src * 5 + tgt)
                            if not np.isfinite(result["p_value"]) or not np.isfinite(result["raw_te"]):
                                raise ValueError("Nonfinite pair statistic")
                            row.update(available=True, p_value=result["p_value"], raw_te_nats=result["raw_te"],
                                       ete_nats=result["ete"], null_mean_nats=result["null_mean"])
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            row["invalid_reason"] = str(exc)
                        records.append(row)
                        stream.write(json.dumps(json_safe(row)) + "\n")
                        stream.flush()
            print(case + " crossed controls complete", flush=True)
    if file_hashes(PRODUCTION) != frozen:
        raise RuntimeError("Production changed during crossed controls")
    selected = [r for r in baseline if r["case"] in plan["cases"] and
                ((r["source"], r["target"]) == (0, 1) or
                 (r["case"] == "pca_common_driver" and (r["source"], r["target"]) == (1, 0)))]
    result = {"protocol": plan, "production_unchanged": True, "new_pair_count": len(records),
              "new_available_pairs": sum(r["available"] for r in records), "summary": summarize(selected + records)}
    (crossed / "RESULTS.json").write_text(json.dumps(json_safe(result), indent=2) + "\n")
    print(crossed / "RESULTS.json")


if __name__ == "__main__":
    main()
