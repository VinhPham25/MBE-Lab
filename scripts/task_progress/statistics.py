"""Paired coverage, subject-level inference, and transparent study reports."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import html
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import spearmanr

from task_progress.methods import ARMS, METHODS, PAIRS, ROIS


def bh_five(rows):
    """Five predeclared primary methods, including unavailable tests as p=1."""
    p = np.array([r.get("p_auc") if r.get("p_auc") is not None else 1.0 for r in rows])
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * 5 / np.arange(1, len(p) + 1))[::-1])[::-1]
    for index, value in zip(order, adjusted):
        rows[index]["q_five_methods"] = min(float(value), 1.0) if rows[index].get("p_auc") is not None else None


def paired_features(subjects, method):
    X = {arm: np.array([s["arms"][arm]["subject_values"][method] for s in subjects], dtype=float)
         for arm in ARMS}
    common = np.isfinite(X[ARMS[0]]) & np.isfinite(X[ARMS[1]])
    for arm in ARMS:
        X[arm] = np.where(common, X[arm], np.nan)
    keep = common.any(axis=1)
    return {arm: x[keep] for arm, x in X.items()}, keep, common


def correlations(X, duration, y):
    result = {}
    for scope, rows in (("overall", np.ones(len(y), bool)), ("Expert", y == 1), ("Novice", y == 0)):
        rhos = []
        for col in X.T:
            ok = rows & np.isfinite(col) & np.isfinite(duration)
            if ok.sum() >= 3 and np.ptp(col[ok]) > 0 and np.ptp(duration[ok]) > 0:
                rhos.append(float(spearmanr(col[ok], duration[ok]).statistic))
        result[scope] = dict(edges=len(rhos), median_abs_rho=float(np.median(np.abs(rhos))) if rhos else None,
                             median_rho=float(np.median(rhos)) if rhos else None)
    return result


def classification_job(subjects, cohort, method, permutations, real):
    from group_discrimination import classify as C
    from task_progress.run_study import stable_seed
    X, keep, common = paired_features(subjects, method)
    kept = [s for s, ok in zip(subjects, keep) if ok]
    y = np.array([int(s["metadata"]["group"] == "Expert") for s in kept])
    duration = np.array([np.mean([(n - 1) / 25 for n in s["metadata"]["original_trial_samples"][:2]]) for s in kept])
    rows = []
    base = dict(cohort=cohort, method=method, requested_subjects=len(subjects), n_subjects=len(y),
                n_expert=int(y.sum()), n_novice=int(len(y) - y.sum()),
                subjects=[s["metadata"]["subject"] for s in kept],
                excluded_subjects=[s["metadata"]["subject"] for s, ok in zip(subjects, keep) if not ok],
                common_finite_subject_edges=int(common.sum()), duration_adjustment="descriptive sensitivity; no conditional-null claim")
    if len(y) < 4 or y.sum() < 2 or (len(y) - y.sum()) < 2:
        return [{**base, "arm": arm, "status": "insufficient subject/group coverage", "auc": None, "p_auc": None} for arm in ARMS]
    seed = stable_seed(cohort, "permutations")
    perms, exact = C.relabelings(y, max_exact=2000 if real else 0, n_random=permutations, seed=seed)
    duration_scores = C.loso_scores(duration[:, None], y, "logistic") if np.ptp(duration) > 0 else None
    duration_auc = C.score_metrics(y, duration_scores)["auc"] if duration_scores is not None else None
    for arm in ARMS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            test = C.classification_test(X[arm], y, "logistic", perms)
            scores = C.loso_scores(X[arm], y, "logistic")
            adjusted = C.loso_scores(np.column_stack([X[arm], duration]), y, "logistic", residualize=True)
        rows.append(dict(**base, arm=arm, status="complete", **test, exact_permutations=exact,
                         scores=scores, labels=y, duration_only_auc=duration_auc,
                         duration_adjusted_auc=C.score_metrics(y, adjusted)["auc"],
                         duration_correlations=correlations(X[arm], duration, y)))
    return rows


def coverage_rows(subjects):
    rows = []
    for subject in subjects:
        meta = subject["metadata"]
        for arm in ARMS:
            result = subject["arms"][arm]
            for method in subject["methods"]:
                for pi, (src, tgt) in enumerate(PAIRS):
                    trial = np.array(result["trial_values"][method], float)[:, pi]
                    rows.append(dict(cohort=meta["cohort"], subject=meta["subject"], group=meta["group"],
                                     arm=arm, method=method, connection=f"{ROIS[src]}-->{ROIS[tgt]}",
                                     trial1_available=bool(np.isfinite(trial[0])), trial2_available=bool(np.isfinite(trial[1])),
                                     retained=bool(np.isfinite(trial).all()),
                                     trial1_reason=result["diagnostics"][0]["reasons"][method][pi],
                                     trial2_reason=result["diagnostics"][1]["reasons"][method][pi]))
    return rows


def analyze(output, dataset, permutations=999, workers=4):
    from task_progress.run_study import guard, immutable_json, sha, validate_inputs, write_csv
    guard(output)
    root = Path(output) / dataset
    inputs = validate_inputs(output, dataset)
    paths = sorted((root / "subjects").rglob("features.json"))
    if not inputs or len(inputs) != len(paths):
        raise ValueError(f"Incomplete {dataset} study: {len(paths)}/{len(inputs)} subjects; finish features first")
    subjects = []
    for path in paths:
        s = json.loads(path.read_text())
        inp = root / "inputs" / path.parent.relative_to(root / "subjects") / "input.json"
        if s["input_sha256"] != sha(inp) or s["methods"] != list(METHODS):
            raise ValueError(f"Input/method mismatch: {path}")
        if sha(inp.with_name("signals.npz")) != s["metadata"]["signals_sha256"]:
            raise ValueError(f"Signal checksum failed: {path}")
        subjects.append(s)
    cohorts = {}
    for s in subjects:
        cohorts.setdefault(s["metadata"]["cohort"], []).append(s)
    for cohort, ss in cohorts.items():
        expected = 13 if dataset == "real" else ss[0]["metadata"]["size"]
        if len(ss) != expected:
            raise ValueError(f"Incomplete cohort {cohort}: {len(ss)}/{expected}")
    write_csv(root / "coverage.csv", coverage_rows(subjects))
    # Checkpoint each method's exact/random permutation result independently.
    jobs = []
    results = []
    for cohort, ss in cohorts.items():
        for method in METHODS:
            path = root / "analysis" / cohort / f"{method}.json"
            signature = dict(features={s["metadata"]["subject"]: sha(root / "subjects" / (Path(cohort) if dataset != "real" else Path()) / s["metadata"]["subject"] / "features.json") for s in ss},
                             permutations="exact" if dataset == "real" else permutations)
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["signature"] != signature:
                    raise ValueError(f"Analysis checkpoint mismatch: {path}")
                results.extend(saved["rows"])
            else:
                jobs.append((cohort, method, ss, path, signature))
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(classification_job, ss, cohort, method, permutations, dataset == "real"): (path, signature)
                   for cohort, method, ss, path, signature in jobs}
        for future in as_completed(futures):
            path, signature = futures[future]
            rows = future.result()
            immutable_json(path, dict(signature=signature, rows=rows))
            results.extend(rows)
            print(f"analyzed {path.parent.name} {path.stem}", flush=True)
    results = json.loads(json.dumps(results, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x))
    for cohort in cohorts:
        primary = [r for r in results if r["cohort"] == cohort and r["arm"] == "normalized"]
        bh_five(primary)
    results.sort(key=lambda r: (r["cohort"], r["method"], r["arm"]))
    immutable_json(root / "classification.json", results)
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in results]
    write_csv(root / "classification.csv", flat)
    return results


def report(output):
    """Standalone report with completion counts, paired outcomes, and limits."""
    from task_progress.run_study import immutable_json
    output = Path(output)
    sections = []
    for dataset in ("real", "simulated"):
        root = output / dataset
        expected = len(list((root / "inputs").rglob("input.json")))
        completed = len(list((root / "subjects").rglob("features.json")))
        sealed = (root / "input_manifest.json").exists()
        sections.append(f"<h2>{dataset.title()}</h2><p>Feature extraction: {completed}/{expected} prepared subjects. "
                        f"Input preparation {'complete' if sealed else 'not complete'}.</p>")
        path = root / "classification.json"
        if not path.exists():
            sections.append("<p>Classification is not complete. No outcome claim is available.</p>")
            continue
        results = json.loads(path.read_text())
        sections.append("<p>AUC is reported as observed; values below 0.5 are not reversed. "
                        "Normalized/control rows use the same available subject–edge pairs. "
                        "Only normalized tests receive the five-method primary correction.</p>")
        columns = ["cohort", "method", "arm", "n_subjects", "auc", "p_auc", "q_five_methods", "duration_only_auc", "duration_adjusted_auc",
                   "duration_rho_overall", "duration_rho_Expert", "duration_rho_Novice"]
        table = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr></thead><tbody>"
        for row in results:
            def cell(key):
                value = (row.get("duration_correlations", {}).get(key.removeprefix("duration_rho_"), {}).get("median_abs_rho")
                         if key.startswith("duration_rho_") else row.get(key))
                return "unavailable" if value is None else f"{value:.3f}" if isinstance(value, float) else html.escape(str(value))
            table += "<tr>" + "".join(f"<td>{cell(c)}</td>" for c in columns) + "</tr>"
        sections.append(table + "</tbody></table>")
        sections.append("<p>Duration rho columns summarize the median absolute per-edge Spearman correlation "
                        "with original mean trial duration, overall and within each group. "
                        "Unavailable correlations include constant-duration controls. Exact values and edge counts "
                        "are in classification.json; trial-level availability/reasons are in coverage.csv.</p>")
        if dataset == "simulated":
            summary = []
            for method in METHODS:
                for arm in ARMS:
                    for duration in ("unequal", "equal"):
                        for effect in (0, .5, 1):
                            rr = [r for r in results if r["method"] == method and r["arm"] == arm
                                  and f"effect{effect:g}_{duration}" in r["cohort"]
                                  and "S1_" in r["cohort"] and "realistic" in r["cohort"] and r.get("auc") is not None]
                            if rr:
                                summary.append(dict(method=method, arm=arm, duration=duration, effect=effect,
                                                    cohorts=len(rr), median_auc=float(np.median([r["auc"] for r in rr])),
                                                    nominal_rejections=sum(r["p_auc"] <= .05 for r in rr if r.get("p_auc") is not None)))
            immutable_json(root / "simulation_summary.json", summary)
    text = """<!doctype html><html><head><meta charset="utf-8"><title>Task-progress averaging study</title>
<style>body{font:15px system-ui;max-width:1500px;margin:36px auto;padding:0 24px;color:#202020}h1{font-size:26px}h2{margin-top:32px}table{border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:7px;border-bottom:1px solid #ddd}th{position:sticky;top:0;background:#fff}p{max-width:950px;line-height:1.6}</style></head><body>
<h1>Task-progress averaging: 450 points per complete trial</h1>
<p>Protocol: November 21, 2026. Every subject contributes complete trials 1 and 2 equally.
Fractional-overlap bin averages retain every sample. Longer recordings average more original samples per bin.
The paired control uses the first 54 seconds of the same corrected trials.</p>
<p><strong>Interpretation:</strong> normalized lags and frequencies refer to task progress, not physiological seconds.
Equal point counts do not guarantee equal information or remove all duration effects. Different averaging widths change smoothing.
Full-task progress need not align the same surgical subtasks. Phase 4 and Method 3 share a symbolic fit.
Real cohort findings are exploratory (13 subjects); structural ROI omissions and estimator failures remain explicit.
Duration-adjusted AUC is a descriptive sensitivity, not a conditional independence test.
Observed TE is not calibrated edge significance, and higher AUC is not a success criterion.</p>
""" + "\n".join(sections) + "</body></html>"
    (output / "report.html").write_text(text)
    print(output / "report.html")
