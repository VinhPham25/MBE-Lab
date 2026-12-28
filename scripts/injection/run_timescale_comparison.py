"""Frozen HRF-like signed/envelope timescale calibration and held-out cohort probe.

Research only; does not change production TE. Run long work in detached screen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from continuous_joint_te import ksg_cmi
from group_discrimination.classify import make_classifier
from injection.run_history_calibration import clopper_pearson, matrices, predictability, upper_tail_p
from injection.run_representation_pilot import ROOT, write_csv
from injection.run_smooth_representation_controls import fit_target, simulate_target
from injection.timescale_controls import (
    COUPLINGS, FS, GAPS, LAG, N, PAIRS, WARMUP, leakage_audit, make_pair,
    oracle_target, paired_recordings, representation,
)

OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2/timescale_comparison"
KINDS = ("signed", "envelope")


def estimate(pair, exclusion, seed, target=None):
    return float(ksg_cmi(*matrices(pair, target)[0], k=4, theiler=exclusion,
                         times=pair["times"], seed=seed)["cmi_nats"])


def calibration_case(seed, coupling, draws):
    training, evaluation, exclusion, delays = paired_recordings(seed, coupling)
    pairs, observations, metrics, failures = {}, {}, {}, {}
    for gap in GAPS:
        for kind in KINDS:
            key = gap, kind
            pair = make_pair(evaluation.window, training.window, kind, gap)
            pairs[key] = pair
            metrics[key] = predictability(*matrices(pair), 2)
            try:
                observations[key] = estimate(pair, exclusion, seed)
                failures[key] = ""
            except (ValueError, np.linalg.LinAlgError) as exc:
                observations[key], failures[key] = None, str(exc)
    params = fit_target(training.window, full=True)
    rows = []
    for method in ("oracle_neural", "fitted_ar2_full_remove"):
        keys = list(pairs) if method == "oracle_neural" else [(25, kind) for kind in KINDS]
        statistics = {key: [] for key in keys}
        reasons = {key: failures[key] for key in keys}
        for draw in range(draws):
            if all(reasons[key] for key in keys):
                break
            rng = np.random.default_rng([20261114, 1227, seed, draw])
            try:
                if method == "oracle_neural":
                    target_signal = oracle_target(evaluation, rng)
                else:
                    # This model fits the ALREADY PROCESSED signed signal.
                    # Filtering again would change the declared AR null law.
                    target_signal = simulate_target(evaluation.processed, params,
                                                    rng.normal(size=evaluation.processed.shape[1]))[-N:]
            except (ValueError, np.linalg.LinAlgError) as exc:
                for key in keys:
                    reasons[key] = reasons[key] or str(exc)
                break
            represented = {kind: representation(target_signal, kind) for kind in KINDS}
            for key in keys:
                if reasons[key]:
                    continue
                try:
                    statistics[key].append(estimate(pairs[key], exclusion, seed, represented[key[1]]))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    reasons[key] = str(exc)
        for gap, kind in keys:
            key = gap, kind
            p = upper_tail_p(observations[key], statistics[key]) if len(statistics[key]) == draws else None
            rows.append(dict(seed=seed, coupling=coupling, gap_samples=gap, gap_seconds=gap / FS,
                             representation=kind, null_method=method, samples=N, aligned_rows=1026,
                             joint_dimension=11, theiler_samples=exclusion,
                             training_acf_delays=json.dumps(delays), observed=observations[key],
                             null_mean=float(np.mean(statistics[key])) if statistics[key] else None,
                             p_value=p, rejected=p <= .05 if p is not None else None,
                             draws_requested=draws, draws_valid=len(statistics[key]),
                             unavailable_reason=reasons[key], **metrics[key],
                             fitted_parameters=json.dumps(params, sort_keys=True)))
    return rows


def cohort_design(subjects):
    if subjects % 4 or subjects < 16:
        raise ValueError("Cohort subjects must be >=16 and divisible by four")
    rng = np.random.default_rng([20261114, 1301])
    result = []
    for partition in ("train", "test"):
        labels = np.repeat([0, 1], subjects // 4)
        rng.shuffle(labels)
        for group in labels:
            result.append(dict(subject=120000 + len(result), partition=partition, group=int(group)))
    return result


def cohort_case(subject, coupling, trials):
    rows = []
    for trial in range(trials):
        seed = subject * 10 + trial
        training, evaluation, exclusion, _ = paired_recordings(seed, coupling, subject=subject)
        for source, target in PAIRS:
            for gap in GAPS:
                for kind in KINDS:
                    pair = make_pair(evaluation.window, training.window, kind, gap, source, target)
                    try:
                        value, reason = estimate(pair, exclusion, seed), ""
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        value, reason = None, str(exc)
                    rows.append(dict(subject=subject, coupling=coupling, trial=trial,
                                     source=source, target=target, gap_samples=gap,
                                     gap_seconds=gap / FS, representation=kind, ksg=value,
                                     theiler_samples=exclusion, unavailable_reason=reason))
    return rows


def checkpoint_jobs(path, jobs, function, workers, key_fields):
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    completed = {tuple(str(row[k]) for k in key_fields) for row in rows}
    remaining = [job for job in jobs if tuple(str(x) for x in job[:len(key_fields)]) not in completed]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, *job) for job in remaining]
        for index, future in enumerate(as_completed(futures), len(completed) + 1):
            rows.extend(future.result())
            write_csv(path.with_suffix(".tmp"), rows)
            path.with_suffix(".tmp").replace(path)
            if index % 10 == 0 or index == len(jobs):
                print(f"{path.stem} {index}/{len(jobs)}: {time.perf_counter() - start:.0f}s", flush=True)
    return rows


def summarize_calibration(rows):
    result = []
    groups = sorted({(float(r["coupling"]), int(r["gap_samples"]), r["representation"], r["null_method"]) for r in rows})
    for coupling, gap, kind, method in groups:
        selected = [r for r in rows if (float(r["coupling"]), int(r["gap_samples"]), r["representation"], r["null_method"]) == (coupling, gap, kind, method)]
        valid = [r for r in selected if r["p_value"] not in (None, "")]
        rejected = sum(float(r["p_value"]) <= .05 for r in valid)
        lo, hi = clopper_pearson(rejected, len(valid))
        result.append(dict(coupling=coupling, gap_samples=gap, gap_seconds=gap / FS,
                           representation=kind, null_method=method, requested=len(selected),
                           available=len(valid), rejected=rejected,
                           rejection_rate=rejected / len(valid) if valid else None,
                           ci95_low=lo, ci95_high=hi,
                           operational_yield=rejected / len(selected),
                           median_observed=(float(np.median([float(r["observed"]) for r in selected if r["observed"] not in (None, "")])) if any(r["observed"] not in (None, "") for r in selected) else None),
                           median_own_r2=float(np.median([float(r["own_r2"]) for r in selected])),
                           median_source_gain=float(np.median([float(r["source_log_mse_gain"]) for r in selected]))))
    return result


def subject_profiles(rows, design, trials):
    """Matched available-trial means; never propagate one NaN or silently fill it."""
    profiles, coverage = [], []
    for subject in design:
        sid = subject["subject"]
        selected = [r for r in rows if int(r["subject"]) == sid]
        couplings = COUPLINGS if subject["group"] else (0.,)
        expected_per_trial = len(couplings) * len(PAIRS) * len(GAPS) * len(KINDS)
        valid_trials = []
        for trial in range(trials):
            rr = [r for r in selected if int(r["trial"]) == trial]
            if len(rr) == expected_per_trial and all(r["ksg"] not in (None, "") for r in rr):
                valid_trials.append(trial)
        available = len(valid_trials) >= 2
        coverage.append(dict(**subject, trials_requested=trials, common_valid_trials=len(valid_trials),
                             included=available, valid_trial_ids=json.dumps(valid_trials)))
        if not available:
            continue
        for coupling in couplings:
            for gap in GAPS:
                for kind in KINDS:
                    feature_values = []
                    for source, target in PAIRS:
                        rr = [r for r in selected if float(r["coupling"]) == coupling
                              and int(r["gap_samples"]) == gap and r["representation"] == kind
                              and int(r["source"]) == source and int(r["target"]) == target
                              and int(r["trial"]) in valid_trials]
                        assert len(rr) == len(valid_trials)
                        feature_values.append(float(np.mean([float(r["ksg"]) for r in rr])))
                    profiles.append(dict(**subject, coupling=coupling, gap_samples=gap,
                                         representation=kind, common_valid_trials=len(valid_trials),
                                         forward=feature_values[0], reverse=feature_values[1], unrelated=feature_values[2]))
    return profiles, coverage


def bootstrap_auc(labels, scores, indices):
    negative, positive = indices
    a, b = scores[positive], scores[negative]
    comparisons = a[:, :, None] - b[:, None, :]
    return (np.mean(comparisons > 0, axis=(1, 2)) + .5 * np.mean(comparisons == 0, axis=(1, 2)))


def classify_cohort(rows, design, trials):
    from sklearn.metrics import roc_auc_score
    profiles, coverage = subject_profiles(rows, design, trials)
    write_csv(OUT / "subject_profiles.csv", profiles)
    write_csv(OUT / "cohort_coverage.csv", coverage)
    lookup = {(p["subject"], p["coupling"], p["gap_samples"], p["representation"]): p for p in profiles}
    included = [s for s in design if any(p["subject"] == s["subject"] for p in profiles)]
    train_subjects = [s for s in included if s["partition"] == "train"]
    test_subjects = [s for s in included if s["partition"] == "test"]
    y_train = np.array([s["group"] for s in train_subjects])
    y_test = np.array([s["group"] for s in test_subjects])
    if min(len(np.unique(y_train)), len(np.unique(y_test))) < 2:
        return dict(available=False, reason="Both groups required in classifier train and test sets")
    rng = np.random.default_rng([20261114, 1302])
    indices = tuple(rng.choice(np.flatnonzero(y_test == group), size=(2000, sum(y_test == group)), replace=True) for group in (0, 1))
    summaries, predictions, boots = [], [], {}
    for strength in COUPLINGS:
        for gap in GAPS:
            for kind in KINDS:
                def features(subjects):
                    pp = [lookup[s["subject"], strength if s["group"] else 0., gap, kind] for s in subjects]
                    return np.array([[p["forward"], p["reverse"], p["unrelated"]] for p in pp])
                model = make_classifier("logistic")
                model.fit(features(train_subjects), y_train)
                scores = model.decision_function(features(test_subjects))
                auc = float(roc_auc_score(y_test, scores))
                bs = bootstrap_auc(y_test, scores, indices)
                boots[strength, gap, kind] = bs
                lo, hi = np.percentile(bs, [2.5, 97.5])
                summaries.append(dict(group_coupling=strength, gap_samples=gap, gap_seconds=gap / FS,
                                      representation=kind, auc=auc, ci95_low=float(lo), ci95_high=float(hi),
                                      train_subjects=len(train_subjects), test_subjects=len(test_subjects),
                                      train_group0=int(sum(y_train == 0)), train_group1=int(sum(y_train == 1)),
                                      test_group0=int(sum(y_test == 0)), test_group1=int(sum(y_test == 1))))
                for subject, score in zip(test_subjects, scores):
                    predictions.append(dict(**subject, group_coupling=strength, gap_samples=gap,
                                            representation=kind, score=float(score)))
    write_csv(OUT / "classification_predictions.csv", predictions)
    differences = []
    for strength in COUPLINGS:
        for gap in GAPS:
            bs = boots[strength, gap, "signed"] - boots[strength, gap, "envelope"]
            selected = {r["representation"]: r["auc"] for r in summaries if r["group_coupling"] == strength and r["gap_samples"] == gap}
            lo, hi = np.percentile(bs, [2.5, 97.5])
            differences.append(dict(group_coupling=strength, gap_samples=gap, gap_seconds=gap / FS,
                                    signed_minus_envelope_auc=selected["signed"] - selected["envelope"],
                                    ci95_low=float(lo), ci95_high=float(hi)))
    return dict(available=True, models=summaries, paired_auc_differences=differences,
                coverage=coverage, features=["planted forward", "reverse", "unrelated"],
                uncertainty="2000 paired stratified test-subject bootstrap draws, conditional on fitted classifier; no training-model uncertainty",
                limitations=["Single held-out synthetic cohort; three preset diagnostic edges, not the full 20-edge method.",
                             "All horizons reported; no test-label tuning or best-horizon selection.",
                             "No claims about real Expert/Novice AUC; duration and trial counts matched."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "calibration", "cohort"), default="all")
    parser.add_argument("--null-reps", type=int, default=100)
    parser.add_argument("--power-reps", type=int, default=20)
    parser.add_argument("--draws", type=int, default=39)
    parser.add_argument("--subjects", type=int, default=80)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.null_reps, args.power_reps, args.draws, args.workers) < 1 or args.trials < 2:
        parser.error("Positive counts and at least two trials required")
    design = cohort_design(args.subjects)
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), SCRIPTS / "injection/timescale_controls.py", SCRIPTS / "continuous_joint_te.py",
             SCRIPTS / "injection/run_history_calibration.py", SCRIPTS / "injection/run_representation_pilot.py",
             SCRIPTS / "injection/run_smooth_representation_controls.py", SCRIPTS / "simulation/network_sim.py",
             SCRIPTS / "group_discrimination/classify.py",
             ROOT / "code/stage_e_transfer_entropy/phase_1/01_bivariate_dspte_core.py"]
    protocol = dict(version=1, null_reps=args.null_reps, power_reps=args.power_reps, draws=args.draws,
                    subjects=args.subjects, trials=args.trials, fs=FS, n=N, warmup=WARMUP,
                    gaps_samples=list(GAPS), gaps_seconds=[gap / FS for gap in GAPS],
                    source_lag_samples=LAG, embedding_spacing_samples=25, depth=2, joint_dimension=11,
                    couplings=list(COUPLINGS), alpha=.05, fitted_null_gap_samples=25,
                    cohort_features=[list(pair) for pair in PAIRS], common_valid_trials_minimum=2,
                    primary_gap_samples=25, no_threshold_or_horizon_tuning=True,
                    measurement="heterogeneous causal double-gamma HRFs; observed and hidden neural drivers; hidden systemic physiology/drift; measurement SD0.3; offline 0.5Hz low-pass",
                    source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = OUT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        parser.error("Changed source/protocol: preserve outputs and use a separate directory")
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    write_csv(OUT / "leakage_audit.csv", leakage_audit())
    write_csv(OUT / "cohort_design.csv", design)
    if args.stage in ("all", "calibration"):
        jobs = [(seed, 0., args.draws) for seed in range(100000, 100000 + args.null_reps)]
        jobs += [(seed, coupling, args.draws) for coupling in COUPLINGS[1:] for seed in range(110000, 110000 + args.power_reps)]
        calibration = checkpoint_jobs(OUT / "calibration_records.csv", jobs, calibration_case,
                                      args.workers, ("seed", "coupling"))
        (OUT / "calibration_summary.json").write_text(json.dumps(summarize_calibration(calibration), indent=2) + "\n")
    if args.stage in ("all", "cohort"):
        jobs = [(s["subject"], coupling, args.trials) for s in design
                for coupling in (COUPLINGS if s["group"] else (0.,))]
        records = checkpoint_jobs(OUT / "cohort_records.csv", jobs, cohort_case,
                                  args.workers, ("subject", "coupling"))
        report = classify_cohort(records, design, args.trials)
        (OUT / "classification_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Timescale study stage completed", flush=True)


if __name__ == "__main__":
    main()
