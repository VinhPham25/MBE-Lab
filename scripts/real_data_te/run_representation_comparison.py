"""Frozen, paired real-data NG-free signed/envelope research comparison.

See docs/TE_REAL_REPRESENTATION_PROTOCOL.md. Run from the repository root;
long feature/replay/permutation jobs belong in detached screen.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import hilbert
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from real_data_te.audit_representation_inputs import OUT, FIX, sha, load_subject
from real_data_te import run_real_data_te as R
from continuous_joint_te import pair_inputs, estimator_inputs, ksg_cmi
from evaluate_envelope_refinement import get_p4
from joint_history_te import independent_trial_window
from group_discrimination.classify import loso_scores, score_metrics, relabelings

ROIS, PAIRS, LABELS = R.CANONICAL, R.PAIRS, R.LABELS
KINDS, GAPS, SCOPES = ("signed", "envelope"), (25, 1), ("available", "common3")
N, TAU, LAG, START = 1351, 25, 50, 75


def immutable_json(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Immutable artifact mismatch: {path}")
    if not path.exists():
        path.write_text(content)


def sources():
    paths = [Path(__file__), Path(__file__).with_name("audit_representation_inputs.py"),
             ROOT / "docs/TE_REAL_REPRESENTATION_PROTOCOL.md",
             ROOT / "scripts/continuous_joint_te.py", ROOT / "scripts/diagnose_joint_envelope_te.py",
             ROOT / "scripts/evaluate_envelope_refinement.py", Path(R.__file__),
             ROOT / "scripts/group_discrimination/classify.py",
             ROOT / "scripts/cp_conditioner/ksg_arms.py", ROOT / "scripts/cp_conditioner/cp_continuous_te.py",
             ROOT / "code/stage_e_transfer_entropy/joint_history_te.py",
             ROOT / "code/stage_e_transfer_entropy/conditional_te.py",
             ROOT / "code/stage_e_transfer_entropy/utils_te.py",
             ROOT / "code/stage_d_granger/01_extract_roi_signals.py",
             ROOT / "code/stage_d_granger/02_trial_segmentation.py",
             ROOT / "code/stage_d_granger/utils_gc.py", Path(get_p4().__file__),
             Path(get_p4()._get_core().__file__),
             ROOT / "code/stage_b_preprocessing/06_ols_regression.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def protocol():
    audit = json.loads((OUT / "input_audit.json").read_text())
    return dict(version=1, date="2026-11-15", samples=N, sfreq=25, rows=[START, N - 1],
                kinds=KINDS, gaps=GAPS, scopes=SCOPES, source_offsets=[50, 75],
                trials=[1, 2], primary=dict(scope="available", gap=25, trials=1),
                draws=0, k=4, classifier="LOSO fixed logistic C=1; fold-only median imputation/scaling",
                source_hashes=sources(), input_audit_sha256=sha(OUT / "input_audit.json"),
                subjects=[dict(subject=r["subject"], group=r["group"]) for r in audit["subjects"]],
                input_hashes={p: h for r in audit["subjects"] for p, h in r["files"].items()})


def guard(freeze=False):
    current = json.loads(json.dumps(protocol()))
    p = OUT / "protocol.json"
    if not p.exists() and not freeze:
        raise ValueError("Freeze protocol before computing outcomes")
    immutable_json(p, current)
    for rel, expected in current["input_hashes"].items():
        if sha(ROOT / rel) != expected:
            raise ValueError(f"Changed input: {rel}")
    return current


def represented(values, kind):
    if kind == "signed":
        return np.array(values, dtype=float, copy=True)
    if kind == "envelope":
        return np.abs(hilbert(values, axis=1))
    raise ValueError(kind)


def exclusion(training):
    delay = get_p4()._get_core().compute_embedding_delay
    delays = {kind: [int(delay(row)) for row in represented(training, kind)] for kind in KINDS}
    return max(25, TAU, 2 * max(d for ds in delays.values() for d in ds)), delays


def make_pair(evaluation, training, kind, gap, source, target, theiler):
    if evaluation.shape != training.shape or evaluation.shape[1] != N:
        raise ValueError("Matching 1351-sample ROI windows required")
    if np.shares_memory(evaluation, training) or np.array_equal(evaluation, training):
        raise ValueError("Disjoint estimator training/evaluation windows required")
    ev, tr = represented(evaluation, kind), represented(training, kind)
    if not np.isfinite(ev).all() or not np.isfinite(tr).all():
        raise ValueError("Finite ROI windows required")
    embed = lambda a: [np.column_stack([r[TAU:], r[:-TAU]]) for r in a]
    lags = np.full((len(ev), len(ev)), gap, int)
    lags[source, target] = LAG
    prepared = dict(amplitudes=ev, training_amplitudes=tr, vectors=embed(ev),
                    training_vectors=embed(tr), history_lags=lags, tau=TAU, d=2,
                    span=TAU, theiler=theiler, u_max=START - TAU)
    pair = pair_inputs(prepared, source, target)
    pair["yp"] = prepared["vectors"][target][pair["t"] - gap]
    pair["ypt"] = prepared["training_vectors"][target][pair["t"] - gap]
    if pair["pca"]["rank"] != 2 * (len(ev) - 2):
        raise ValueError("Conditioner rank loss: expected full dimension")
    return pair


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def array_sha(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def subject_job(subject):
    logging.disable(logging.CRITICAL)
    import mne
    mne.set_log_level("ERROR")
    data, names, fs, raw, segments, *_ = load_subject(subject)
    del raw
    if fs != 25 or len(segments) < 2:
        raise ValueError(f"Missing required trials: {subject}")
    rows, windows, baseline = [], [], []
    for trial in (1, 2):
        a, b = segments[trial - 1]
        ev = data[:, a:a + N]
        tr, tid = independent_trial_window(data, segments, trial - 1, N)
        train_index = int(tid.split("_")[-1]) - 1
        start_train = segments[train_index][0]
        assert a + N <= b + 1 and (start_train + N <= a or a + N <= start_train)
        theiler, delays = exclusion(tr)
        windows.append(dict(subject=subject, trial=trial, training_trial=tid,
                            evaluation_interval=[int(a), int(a + N - 1)],
                            training_interval=[int(start_train), int(start_train + N - 1)],
                            evaluation_sha256=array_sha(ev), training_sha256=array_sha(tr),
                            roi_names=names, theiler=theiler, delays=delays,
                            nominal_min_eligible=max(0, N - START - (2 * theiler + 1))))
        env = represented(ev, "envelope")
        base = dict(subject=subject, trial=trial,
                    mean_trial_duration_s=float(np.mean([y - x + 1 for x, y in segments]) / fs),
                    total_windows=sum(len(range(1350, y - x + 1, 1350)) for x, y in segments))
        for roi in ROIS:
            j = names.index(roi) if roi in names else None
            base[f"variance_{roi}"] = float(np.var(ev[j])) if j is not None else None
            base[f"envelope_{roi}"] = float(np.mean(env[j])) if j is not None else None
            base[f"present_{roi}"] = int(j is not None)
        baseline.append(base)
        for scope in SCOPES:
            keep = list(range(len(names))) if scope == "available" else [names.index(n) for n in ROIS[:3]]
            selected_names = [names[i] for i in keep]
            for gap in GAPS:
                for pi, (s, t) in enumerate(PAIRS):
                    if scope == "common3" and (s >= 3 or t >= 3):
                        continue
                    for kind in KINDS:
                        row = dict(subject=subject, trial=trial, scope=scope, gap=gap,
                                   representation=kind, pair=pi, connection=LABELS[pi],
                                   theiler=theiler, rows=N - START, joint_dimension=2 * len(keep) + 1,
                                   te=None, reason="", min_eligible=None)
                        if ROIS[s] not in selected_names or ROIS[t] not in selected_names:
                            row["reason"] = "structurally missing ROI"
                        else:
                            try:
                                pair = make_pair(ev[keep], tr[keep], kind, gap,
                                                 selected_names.index(ROIS[s]), selected_names.index(ROIS[t]), theiler)
                                x, y, z = estimator_inputs(pair, "full", scalar_future=True)
                                result = ksg_cmi(x, y, z, k=4, theiler=theiler, times=pair["times"],
                                                 seed=R._stable_seed(subject, trial, 1, s, t))
                                row.update(te=float(result["cmi_nats"]), min_eligible=result["min_eligible_neighbors"],
                                           joint_dimension=result["joint_dimension"])
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                row["reason"] = str(exc)
                        rows.append(row)
        print(f"{subject} trial {trial}: exclusion={theiler}, signed/envelope complete", flush=True)
    return dict(rows=rows, windows=windows, baselines=baseline)


def features(workers):
    p = guard()
    directory = OUT / "subjects"
    directory.mkdir(exist_ok=True)
    todo = [s["subject"] for s in p["subjects"] if not (directory / f"sub-{s['subject']}.json").exists()]
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(subject_job, s): s for s in todo}
        for future in as_completed(futures):
            s = futures[future]
            immutable_json(directory / f"sub-{s}.json", future.result())
            print(s, "saved", flush=True)
    rows, windows, baselines = [], [], []
    for s in p["subjects"]:
        saved = json.loads((directory / f"sub-{s['subject']}.json").read_text())
        rows.extend(saved["rows"]); windows.extend(saved["windows"]); baselines.extend(saved["baselines"])
    write_csv(OUT / "window_features.csv", rows)
    immutable_json(OUT / "window_provenance.json", windows)
    immutable_json(OUT / "baselines.json", baselines)


def profiles(rows, subjects, scope, gap, n_trials):
    columns = list(range(20)) if scope == "available" else [i for i, (s, t) in enumerate(PAIRS) if s < 3 and t < 3]
    lookup = {(r["subject"], r["trial"], r["representation"], int(r["pair"])): r["te"]
              for r in rows if r["scope"] == scope and r["gap"] == gap}
    matrices = {k: np.full((len(subjects), len(columns)), np.nan) for k in KINDS}
    coverage = []
    for i, s in enumerate(subjects):
        for j, pi in enumerate(columns):
            values = [[lookup.get((s, tr, k, pi)) for tr in range(1, n_trials + 1)] for k in KINDS]
            if all(v is not None and np.isfinite(v) for seq in values for v in seq):
                for k, seq in zip(KINDS, values):
                    matrices[k][i, j] = np.mean(seq)
        count = int(np.isfinite(matrices["signed"][i]).sum())
        coverage.append(dict(subject=s, paired_features=count, requested_features=len(columns),
                             included=count > 0, requested_trials=n_trials))
    return matrices, columns, coverage


def bootstrap(labels, signed, envelope):
    rng = np.random.default_rng(20261115)
    neg, pos = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    a = rng.choice(neg, (10000, len(neg)))
    b = rng.choice(pos, (10000, len(pos)))
    def auc(scores):
        diff = scores[b][:, :, None] - scores[a][:, None, :]
        return np.mean((diff > 0) + .5 * (diff == 0), axis=(1, 2))
    bs, be = auc(signed), auc(envelope)
    interval = lambda x: list(map(float, np.percentile(x, [2.5, 97.5])))
    return dict(signed_ci95=interval(bs), envelope_ci95=interval(be),
                difference_ci95=interval(bs - be), repeats=10000,
                caveat="Descriptive paired stratified resampling of fixed LOSO scores; not refitted-model uncertainty or a superiority test")


def permutation_job(X, labels):
    return float(roc_auc_score(labels, loso_scores(X, labels, "logistic")))


def analyze(workers):
    p = guard()
    rows = [r for s in p["subjects"] for r in json.loads((OUT / "subjects" / f"sub-{s['subject']}.json").read_text())["rows"]]
    subjects = [s["subject"] for s in p["subjects"]]
    y = np.array([int(s["group"] == "Expert") for s in p["subjects"]])
    results, predictions, feature_records = [], [], []
    for scope in SCOPES:
        for gap in GAPS:
            for nt in (1, 2):
                matrices, columns, coverage = profiles(rows, subjects, scope, gap, nt)
                ok = np.array([r["included"] for r in coverage])
                labels = y[ok]
                entry = dict(scope=scope, gap_samples=gap, trials=nt, requested_subjects=len(subjects),
                             included_subjects=int(ok.sum()), experts=int(labels.sum()), novices=int((labels == 0).sum()),
                             coverage=coverage, representations={})
                if len(np.unique(labels)) < 2 or min(np.bincount(labels)) < 2:
                    entry["unavailable_reason"] = "Insufficient paired subject coverage for LOSO"
                    results.append(entry); continue
                scores = {}
                for kind in KINDS:
                    X = matrices[kind][ok]
                    score = loso_scores(X, labels, "logistic")
                    if not np.isfinite(score).all():
                        raise ValueError("Incomplete LOSO predictions")
                    scores[kind] = score
                    metrics = score_metrics(labels, score)
                    entry["representations"][kind] = metrics
                    for subject, label, v, vals in zip(np.array(subjects)[ok], labels, score, X):
                        predictions.append(dict(subject=subject, label=int(label), scope=scope, gap=gap,
                                                trials=nt, representation=kind, score=float(v)))
                        for pi, value in zip(columns, vals):
                            feature_records.append(dict(subject=subject, scope=scope, gap=gap, trials=nt,
                                                        representation=kind, connection=LABELS[pi],
                                                        te=float(value) if np.isfinite(value) else None))
                entry.update(bootstrap(labels, scores["signed"], scores["envelope"]))
                entry["auc_difference"] = entry["representations"]["signed"]["auc"] - entry["representations"]["envelope"]["auc"]
                if scope == "available" and gap == 25 and nt == 1:
                    perms, exact = relabelings(labels)
                    entry["exact_permutation"] = exact
                    for kind in KINDS:
                        cache = OUT / f"primary_permutation_{kind}.json"
                        if cache.exists():
                            null = json.loads(cache.read_text())
                        else:
                            with ProcessPoolExecutor(workers) as pool:
                                null = list(pool.map(permutation_job, [matrices[kind][ok]] * len(perms), perms, chunksize=8))
                            immutable_json(cache, null)
                        observed = entry["representations"][kind]["auc"]
                        entry["representations"][kind].update(p_auc=float((1 + np.sum(np.array(null) >= observed - 1e-12)) / (1 + len(null))),
                                                              permutations=len(null), null_auc_95=float(np.percentile(null, 95)))
                    baseline = json.loads((OUT / "baselines.json").read_text())
                    baseline_by_subject = {r["subject"]: r for r in baseline if r["trial"] == 1}
                    sets = dict(duration=["mean_trial_duration_s", "total_windows"],
                                roi_mask=[f"present_{r}" for r in ROIS],
                                signal=[f"{m}_{r}" for m in ("variance", "envelope") for r in ROIS])
                    entry["baselines"] = {}
                    for name, cols in sets.items():
                        X = np.array([[baseline_by_subject[s][c] for c in cols] for s in np.array(subjects)[ok]], float)
                        entry["baselines"][name] = score_metrics(labels, loso_scores(X, labels, "logistic"))
                results.append(entry)
                print(scope, gap, nt, entry["included_subjects"], entry["auc_difference"], flush=True)
    report = dict(protocol_sha256=sha(OUT / "protocol.json"), results=results,
                  limitations=["Real cohort only; no known true connectivity or calibrated signed edge significance.",
                               "Small-sample LOSO and descriptive score bootstrap do not establish generalization or representation superiority.",
                               "Missing ROIs alter conditioning dimensions; common-three-ROI sensitivity changes the estimand.",
                               "Matched evaluation time does not remove all task-duration, quality, physiology or preprocessing confounds."])
    immutable_json(OUT / "study_summary.json", report)
    write_csv(OUT / "subject_features.csv", feature_records)
    write_csv(OUT / "loso_predictions.csv", predictions)


def replay():
    guard()
    results = []
    for subject in ("A1", "R8", "R11"):
        data, names, fs, raw, segments, cfg_path, *_ = load_subject(subject)
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text())
        tr, tid = independent_trial_window(data, segments, 0, N)
        a, _ = segments[0]
        output, info = R.run_window(data[:, a:a + N], tr, cfg, get_p4(), 0, subject, 1, 1,
                                    [ROIS.index(n) for n in names], methods=("ng_free",))
        stored = (FIX / "stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free" if subject in ("R8", "R11") else R.OUT) / f"sub-{subject}_ng_free_connectivity.npz"
        historical = np.load(stored, allow_pickle=True)["Tr_1_connectivity"][:, 0]
        computed = np.full(20, np.nan)
        for pi, values in output["ng_free"].items():
            computed[pi] = values["connectivity"]
        both = np.isfinite(computed) & np.isfinite(historical)
        difference = float(np.max(np.abs(computed[both] - historical[both]))) if both.any() else None
        result = dict(subject=subject, stored_file=str(stored.relative_to(ROOT)), stored_sha256=sha(stored),
                      matching_availability=bool(np.array_equal(np.isfinite(computed), np.isfinite(historical))),
                      available_pairs=int(both.sum()), max_abs_difference=difference,
                      equal_within_1e12=bool(both.any() and difference <= 1e-12),
                      computed=[float(x) if np.isfinite(x) else None for x in computed],
                      historical=[float(x) if np.isfinite(x) else None for x in historical], window_info=info)
        results.append(result)
        print("replay", subject, result["available_pairs"], difference, flush=True)
    immutable_json(OUT / "envelope_baseline_replay.json", results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("freeze", "features", "replay", "analyze"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.stage == "freeze": guard(freeze=True)
    elif args.stage == "features": features(args.workers)
    elif args.stage == "replay": replay()
    elif args.stage == "analyze": analyze(args.workers)


if __name__ == "__main__":
    main()
