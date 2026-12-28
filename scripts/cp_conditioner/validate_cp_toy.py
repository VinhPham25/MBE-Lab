"""Toy-benchmark evaluation of the CP conditioner arm, paired with the frozen NG-free validation.

Reruns the SAME toy tasks as `validate_continuous_joint_te.task` for the eight F1 scenarios
(n=1351, 10 seeds each, same fixtures, training seeds, `null_seed`, fitted-null draws) and adds
the KSG arms from `ksg_arms.py` (full / pca2 / pca3 / cp2 / cp3). The frozen records are only READ.

Replication gate: full / pca2 / pca3 are recomputed here and must reproduce the archived
p-values and observed CMI (the draws are not stored, they regenerate from seeds). A failed gate
means the CP comparison is not paired and the run exits non-zero.

Output (research, not production): data/simulated/te_cp_validation/
    PROTOCOL.json     frozen CP settings + source hashes, written BEFORE any evaluation
    records.jsonl     one record per (case, seed) with per-arm results for every assayed pair
    GATE.json         replication-gate result

Usage (from scripts/, single-threaded BLAS):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python cp_conditioner/validate_cp_toy.py --smoke
  ... cp_conditioner/validate_cp_toy.py --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

import sys

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import pair_inputs, prepare_continuous
from cp_conditioner.cp_continuous_te import cp_settings
from diagnose_joint_envelope_te import ROOT, fixture, prepare
from evaluate_envelope_refinement import get_p4, pair_assays, reference_view
from cp_conditioner.ksg_arms import KSG_ARMS, ksg_arm_inference
from nonlinear_mean_te import _simulate_fit, fit_nonlinear_mean
from validate_te_toy import json_safe

OUT = ROOT / "data/simulated/te_cp_validation"
FROZEN = ROOT / "data/simulated/te_continuous_joint_validation/records.jsonl"
CASES = ("independent_white", "independent_ar", "independent_slow_ar", "one_edge",
         "common_driver", "chain", "nonlinear_one_edge", "pca_common_driver")  # = plot_te_toy_f1.CASES
SEEDS, LENGTH, DRAWS = range(13000, 13010), 1351, 39
GATE_MODES = {"ng_free": "full", "ng_free_pca2": "pca2", "ng_free_pca3": "pca3"}
SOURCES = ("cp_conditioner/cp_decomposition.py", "cp_conditioner/cp_continuous_te.py", "cp_conditioner/ksg_arms.py",
           "cp_conditioner/validate_cp_toy.py",
           "continuous_joint_te.py", "nonlinear_mean_te.py", "validate_continuous_joint_te.py")


def source_hashes():
    return {n: hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest() for n in SOURCES}


def task(arguments):
    case, seed, config = arguments
    data, truth, _, metadata = fixture(case, seed, LENGTH)
    training = fixture(case, 100000 + seed, LENGTH)[0]
    continuous = prepare_continuous(data, training, config, get_p4(), native=False)
    meta, tr, ev = prepare(case, training, data, config, get_p4())
    settings = cp_settings(config)
    pairs = []
    for src, tgt in pair_assays(case):
        base, history_mode = reference_view(case, meta, tr, ev, src, tgt, continuous["u_max"])
        lags = base["history_lags"]
        pair = pair_inputs(continuous, src, tgt, lags=lags)
        null_seed = 6100000 + seed * 100 + src * 5 + tgt
        fit_error, nulls = None, {}
        try:
            fit = fit_nonlinear_mean(base, training, src, tgt, continuous["u_max"], native_envelopes=False)
            nulls = {"method3_fitted": _simulate_fit(base, fit, tgt, DRAWS, null_seed)}
        except (ValueError, np.linalg.LinAlgError) as exc:
            fit_error = str(exc)
            nulls = {"method3_fitted": None}
        arms = {}
        for arm in KSG_ARMS:
            res = ksg_arm_inference(arm, continuous, pair, lags, nulls, scalar_future=True,
                                    seed=null_seed, settings=settings)
            null = res["nulls"].get("method3_fitted", {}) if res.get("available") else {}
            arms[arm] = {"available": bool(res["available"]),
                         "observed_nats": res["observed"]["cmi_nats"] if res.get("available") else None,
                         "joint_dimension": res["observed"]["joint_dimension"] if res.get("available") else None,
                         "method3_fitted": {k: null.get(k) for k in ("available", "p_value", "mean_nats",
                                                                    "invalid_reason") if k in null},
                         "invalid_reason": res.get("invalid_reason"), "cp_reason": res.get("cp_reason"),
                         "cp": res.get("cp")}
        pairs.append({"source": src, "target": tgt, "raw_graph_edge": bool(truth[src, tgt]),
                      "history_mode": history_mode, "aligned_rows": len(pair["times"]),
                      "fit_error": fit_error, "arms": arms})
    return json_safe({"case": case, "seed": seed, "n_samples": LENGTH, "pairs": pairs})


def gate(records):
    frozen = {}
    for line in FROZEN.open():
        rec = json.loads(line)
        if rec["case"] in CASES and rec["n_samples"] == LENGTH:
            for p in rec["pairs"]:
                frozen[(rec["case"], rec["seed"], p["source"], p["target"])] = p["continuous"]
    checked = bad = 0
    details = []
    for rec in records:
        for p in rec["pairs"]:
            old = frozen.get((rec["case"], rec["seed"], p["source"], p["target"]))
            if old is None:
                continue
            for arm, mode in GATE_MODES.items():
                ref = old[mode]["scalar_future"]
                new = p["arms"][arm]
                ref_null = ref["nulls"].get("method3_fitted", {})
                same = (ref["available"] == new["available"]
                        and (not ref["available"]
                             or abs(ref["observed"]["cmi_nats"] - new["observed_nats"]) < 1e-12)
                        and ref_null.get("available") == new["method3_fitted"].get("available")
                        and (not ref_null.get("available")
                             or ref_null["p_value"] == new["method3_fitted"]["p_value"]))
                checked += 1
                if not same:
                    bad += 1
                    details.append(dict(case=rec["case"], seed=rec["seed"], pair=[p["source"], p["target"]], arm=arm))
    return {"checked": checked, "mismatches": bad, "passed": bad == 0 and checked > 0,
            "mismatch_details": details[:50]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="3 cases x 2 seeds; writes to <output>/smoke")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    out = args.output / "smoke" if args.smoke else args.output
    out.mkdir(parents=True, exist_ok=True)
    specs = [(c, s, config) for c in CASES for s in SEEDS]
    if args.smoke:
        specs = [(c, s, config) for c in ("one_edge", "common_driver", "pca_common_driver") for s in (13000, 13001)]
    protocol = {"purpose": "CP conditioner arm vs frozen NG-free baselines, toy F1 scenarios",
                "cases": CASES if not args.smoke else "smoke", "seeds": [SEEDS.start, SEEDS.stop - 1],
                "n_samples": LENGTH, "draws": DRAWS, "null": "method3_fitted", "alpha": 0.05,
                "cp_conditioner": cp_settings(config), "arms": {a: s["label"] for a, s in KSG_ARMS.items()},
                "source_sha256": source_hashes(),
                "note": "Settings frozen before evaluation; not tuned on F1."}
    (out / "PROTOCOL.json").write_text(json.dumps(json_safe(protocol), indent=2) + "\n")
    started = time.monotonic()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (out / "records.jsonl").open("w") as stream:
        for i, record in enumerate(pool.map(task, specs), 1):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"{i}/{len(specs)} {record['case']} seed={record['seed']} ({time.monotonic() - started:.0f}s)",
                  flush=True)
    result = gate(records)
    result["source_unchanged"] = source_hashes() == protocol["source_sha256"]
    (out / "GATE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"replication gate: {result['checked'] - result['mismatches']}/{result['checked']} identical; "
          f"passed={result['passed']} source_unchanged={result['source_unchanged']}")
    if not (result["passed"] and result["source_unchanged"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
