"""Independent result checks and export figures for the frozen real-data study."""
from __future__ import annotations

import csv
import json
import platform
from collections import Counter

import numpy as np
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

from real_data_te.run_representation_comparison import (
    OUT, ROOT, KINDS, PAIRS, ROIS, guard, immutable_json, sha,
)
from group_discrimination.classify import make_classifier


def plot(report, provenance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, scope in zip(axes, ("available", "common3")):
        rr = sorted([r for r in report["results"] if r["scope"] == scope], key=lambda r: (r["trials"], -r["gap_samples"]))
        for offset, kind, color in ((-.12, "signed", "#333333"), (.12, "envelope", "#27628c")):
            for j, r in enumerate(rr):
                value = r["representations"][kind]["auc"]
                lo, hi = r[f"{kind}_ci95"]
                ax.plot([j + offset] * 2, [lo, hi], color=color, lw=1.5)
                ax.scatter(j + offset, value, color=color, s=36, label=kind if j == 0 else None)
        ax.set_xticks(range(len(rr)), [f"{r['trials']} trial(s)\n{r['gap_samples']/25:g}s gap\nn={r['included_subjects']}" for r in rr], fontsize=9)
        ax.axhline(.5, color="gray", lw=.7, linestyle="--")
        ax.set_ylim(-.03, 1.03)
        ax.set_title("Available ROIs · 20 features" if scope == "available" else "Common PFC ROIs · 6 features")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Subject LOSO AUC · fixed-score bootstrap 95% interval")
    fig.suptitle("Real Expert/Novice recordings: paired signed HbO and Hilbert envelope")
    fig.tight_layout()
    fig.savefig(OUT / "cross_method_te_panel_real_representation_auc.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    subjects = list(dict.fromkeys(r["subject"] for r in provenance))
    for trial, offset, color in ((1, -.15, "#333333"), (2, .15, "#27628c")):
        values = [next(r["nominal_min_eligible"] for r in provenance if r["subject"] == s and r["trial"] == trial) for s in subjects]
        ax.bar(np.arange(len(subjects)) + offset, values, .28, color=color, label=f"Trial {trial}")
    ax.axhline(4, color="gray", ls="--", lw=.8, label="k=4 required")
    ax.set_xticks(range(len(subjects)), subjects)
    ax.set_ylabel("Minimum eligible neighbors after temporal exclusion")
    ax.set_title("Fixed evaluation time; exclusion learned on the other trial, never capped")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "group_te_bar_real_representation_coverage.png", dpi=170)
    plt.close(fig)


def main():
    protocol = guard()
    audit = json.loads((OUT / "input_audit.json").read_text())
    provenance = json.loads((OUT / "window_provenance.json").read_text())
    report = json.loads((OUT / "study_summary.json").read_text())
    rows = [r for s in protocol["subjects"] for r in json.loads((OUT / "subjects" / f"sub-{s['subject']}.json").read_text())["rows"]]
    assert len(rows) == 2704
    keys = [(r["subject"], r["trial"], r["scope"], r["gap"], r["representation"], r["pair"]) for r in rows]
    assert len(set(keys)) == len(rows)
    assert len(provenance) == 26 and len(audit["subjects"]) == 13
    for r in rows:
        assert r["rows"] == 1276
        assert (r["te"] is None) == bool(r["reason"])
        if r["te"] is not None:
            assert np.isfinite(r["te"]) and r["min_eligible"] >= 4
        assert r["connection"] == f"{ROIS[PAIRS[r['pair']][0]]}-->{ROIS[PAIRS[r['pair']][1]]}"
    for w in provenance:
        a, b = w["evaluation_interval"]; c, d = w["training_interval"]
        assert b < c or d < a
        assert b - a == d - c == 1350
        assert w["evaluation_sha256"] != w["training_sha256"]
        assert w["theiler"] == max(25, 2 * max(x for ds in w["delays"].values() for x in ds))

    # Refit from saved subject features, independent of profile aggregation and
    # the shared loso_scores helper used by the study runner.
    feature_rows = list(csv.DictReader((OUT / "subject_features.csv").open()))
    prediction_rows = list(csv.DictReader((OUT / "loso_predictions.csv").open()))
    max_prediction_error = 0.
    checks = []
    for entry in report["results"]:
        ids = [r["subject"] for r in entry["coverage"] if r["included"]]
        y = np.array([int(next(s["group"] for s in protocol["subjects"] if s["subject"] == sub) == "Expert") for sub in ids])
        for kind in KINDS:
            def matches(r):
                return r["scope"] == entry["scope"] and int(r["gap"]) == entry["gap_samples"] and int(r["trials"]) == entry["trials"] and r["representation"] == kind
            features = [r for r in feature_rows if matches(r)]
            X = np.array([[float(r["te"]) if r["te"] else np.nan for r in features if r["subject"] == sub] for sub in ids])
            scores = []
            for i in range(len(ids)):
                train = np.arange(len(ids)) != i
                model = make_classifier("logistic")
                model.fit(X[train], y[train])
                scores.append(float(model.decision_function(X[i:i + 1])[0]))
            saved = [next(float(r["score"]) for r in prediction_rows if matches(r) and r["subject"] == sub) for sub in ids]
            error = float(np.max(abs(np.array(saved) - scores)))
            max_prediction_error = max(max_prediction_error, error)
            assert error <= 1e-12
            auc = float(roc_auc_score(y, scores))
            assert abs(auc - entry["representations"][kind]["auc"]) <= 1e-12
            checks.append(dict(scope=entry["scope"], gap=entry["gap_samples"], trials=entry["trials"], representation=kind, n=len(ids), auc=auc))
    replay = json.loads((OUT / "envelope_baseline_replay.json").read_text())
    plot(report, provenance)
    report_files = [p for p in OUT.iterdir() if p.is_file() and p.name != "verification.json"]
    verification = dict(passed=True, feature_rows=len(rows), available_feature_rows=sum(r["te"] is not None for r in rows),
                        unavailable_reasons=dict(Counter(r["reason"] for r in rows if r["reason"])),
                        training_evaluation_windows=len(provenance), subjects=len(audit["subjects"]),
                        source_hashes_checked=len(protocol["source_hashes"]), unique_feature_keys=len(set(keys)),
                        independent_classifier_checks=checks, max_prediction_error=max_prediction_error,
                        envelope_replays=[{k: r[k] for k in ("subject", "available_pairs", "matching_availability", "max_abs_difference", "equal_within_1e12")} for r in replay],
                        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                        auditor_sha256=sha(__file__), test_source_sha256=sha(ROOT / "scripts/real_data_te/test_representation_comparison.py"),
                        artifact_hashes={p.name: sha(p) for p in report_files})
    immutable_json(OUT / "verification.json", verification)
    print(json.dumps({k: v for k, v in verification.items() if k not in ("artifact_hashes", "independent_classifier_checks")}, indent=2))


if __name__ == "__main__":
    main()
