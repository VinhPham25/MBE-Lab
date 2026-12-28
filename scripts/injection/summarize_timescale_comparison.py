"""Audit the frozen horizon study and create standalone research figures."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from sklearn.metrics import roc_auc_score

from group_discrimination.classify import make_classifier
import injection.run_timescale_comparison as study
from injection.run_history_calibration import clopper_pearson
from injection.run_timescale_comparison import OUT, ROOT, summarize_calibration


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def audit(protocol, calibration, cohort, classification):
    assert protocol["draws"] == 39
    for name, digest in protocol["source_hashes"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    cases = protocol["null_reps"] + 2 * protocol["power_reps"]
    assert len(calibration) == cases * 12
    cal_keys = [(r["seed"], r["coupling"], r["gap_samples"], r["representation"], r["null_method"]) for r in calibration]
    assert len(set(cal_keys)) == len(cal_keys)
    exclusion = {}
    for row in calibration:
        assert int(row["aligned_rows"]) == 1026 and int(row["joint_dimension"]) == 11
        assert int(row["gap_samples"]) in protocol["gaps_samples"]
        assert int(row["samples"]) == 1351
        exclusion.setdefault(row["seed"], set()).add(row["theiler_samples"])
        available = row["p_value"] != ""
        assert available == (int(row["draws_valid"]) == 39)
        if available:
            p = float(row["p_value"])
            assert .025 <= p <= 1 and abs(40 * p - round(40 * p)) < 1e-9
            assert row["rejected"] == str(p <= .05)
        else:
            assert row["unavailable_reason"]
    assert all(len(values) == 1 for values in exclusion.values())
    saved = json.loads((OUT / "calibration_summary.json").read_text())
    assert saved == summarize_calibration(calibration)
    for r in saved:
        expected = protocol["null_reps"] if r["coupling"] == 0 else protocol["power_reps"]
        assert r["requested"] == expected
    design = read("cohort_design.csv")
    assignments = {int(r["subject"]): r for r in design}
    expected_jobs = sum(3 if int(s["group"]) else 1 for s in design)
    assert len(cohort) == expected_jobs * protocol["trials"] * 30
    cohort_keys = [(r["subject"], r["coupling"], r["trial"], r["source"], r["target"], r["gap_samples"], r["representation"]) for r in cohort]
    assert len(set(cohort_keys)) == len(cohort_keys)
    assert classification["available"], classification
    profiles = read("subject_profiles.csv")
    assert all(np.isfinite([float(r[k]) for k in ("forward", "reverse", "unrelated")]).all() for r in profiles)
    coverage = read("cohort_coverage.csv")
    included = {int(r["subject"]) for r in coverage if r["included"] == "True"}
    assert all(int(r["common_valid_trials"]) >= 2 for r in coverage if r["included"] == "True")
    train_ids = {s for s in included if assignments[s]["partition"] == "train"}
    test_ids = {s for s in included if assignments[s]["partition"] == "test"}
    assert train_ids.isdisjoint(test_ids)
    predictions = read("classification_predictions.csv")
    assert {int(r["subject"]) for r in predictions} == test_ids
    lookup = {(int(r["subject"]), float(r["coupling"]), int(r["gap_samples"]), r["representation"]): r for r in profiles}
    for model in classification["models"]:
        strength, gap, kind = model["group_coupling"], model["gap_samples"], model["representation"]
        selected = [r for r in predictions if float(r["group_coupling"]) == strength and int(r["gap_samples"]) == gap and r["representation"] == kind]
        assert {int(r["subject"]) for r in selected} == test_ids
        labels = np.array([int(r["group"]) for r in selected])
        scores = np.array([float(r["score"]) for r in selected])
        assert abs(roc_auc_score(labels, scores) - model["auc"]) < 1e-12
        # Independently refit each classifier using only the recorded train
        # subjects, proving the saved holdout predictions are reproducible.
        train = sorted(train_ids)
        x_train = np.array([[float(lookup[s, strength if int(assignments[s]["group"]) else 0., gap, kind][k]) for k in ("forward", "reverse", "unrelated")] for s in train])
        y_train = np.array([int(assignments[s]["group"]) for s in train])
        x_test = np.array([[float(lookup[int(r["subject"]), strength if int(r["group"]) else 0., gap, kind][k]) for k in ("forward", "reverse", "unrelated")] for r in selected])
        fitted = make_classifier("logistic").fit(x_train, y_train)
        np.testing.assert_allclose(fitted.decision_function(x_test), scores, atol=1e-12)
    leakage = read("leakage_audit.csv")
    assert len(leakage) == 20
    assert all(float(r["maximum_past_change"]) == 0 for r in leakage if r["filter"] == "causal" and r["representation"] == "signed")
    return dict(passed=True, source_hashes_verified=len(protocol["source_hashes"]),
                calibration_cases=cases, calibration_tests=len(calibration),
                calibration_available=sum(r["p_value"] != "" for r in calibration),
                calibration_unavailable_reasons=dict(Counter(r["unavailable_reason"] for r in calibration if r["unavailable_reason"])),
                cohort_subjects_requested=len(design), cohort_subjects_included=len(included),
                classifier_train_subjects=len(train_ids), classifier_test_subjects=len(test_ids),
                cohort_window_feature_records=len(cohort), classifiers_reproduced=len(classification["models"]),
                leakage_checks=len(leakage), python_version=platform.python_version(),
                numpy_version=np.__version__, scipy_version=scipy.__version__)


def fitted_diagnostics(rows):
    result = []
    for coupling in (0., .35, 1.4):
        selected = [r for r in rows if float(r["coupling"]) == coupling
                    and r["null_method"] == "fitted_ar2_full_remove" and r["representation"] == "signed"]
        parameters = [json.loads(r["fitted_parameters"]) for r in selected]
        result.append(dict(coupling=coupling, requested=len(selected),
                           margin_passes=sum(p["spectral_radius"] < .995 for p in parameters),
                           outside_unit_circle=sum(p["spectral_radius"] >= 1. for p in parameters),
                           radius_range=[min(p["spectral_radius"] for p in parameters), max(p["spectral_radius"] for p in parameters)],
                           median_radius=float(np.median([p["spectral_radius"] for p in parameters])),
                           median_residual_lag1=float(np.median([p["residual_lag1"] for p in parameters])),
                           median_sigma=float(np.median([p["sigma"] for p in parameters]))))
    return result


def strict_duration_sensitivity(cohort, protocol):
    """Separate, pre-score secondary check: exactly two common trials per subject.

    The frozen runner owns a legacy module-level output directory. Temporarily
    redirect only this analysis process to a dedicated child directory, reusing
    its exact aggregation/classifier/bootstrap implementation. Parent files and
    the long-running producer's process state are never changed.
    """
    coverage = read("cohort_coverage.csv")
    chosen = {int(r["subject"]): set(json.loads(r["valid_trial_ids"])[:2])
              for r in coverage if r["included"] == "True"}
    modified = []
    for row in cohort:
        item = dict(row)
        if int(row["trial"]) not in chosen.get(int(row["subject"]), set()):
            item["ksg"] = None
        modified.append(item)
    directory = OUT / "strict_two_trial_sensitivity"
    directory.mkdir(exist_ok=True)
    manifest = dict(parent_protocol_sha256=hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest(),
                    selection="Earliest two jointly valid trials, same subjects, labels, classifier split, configurations and model settings; no outcome selection",
                    evaluated_samples_per_subject=2 * protocol["n"])
    (directory / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    design = [{k: int(v) if k in ("subject", "group") else v for k, v in r.items()} for r in read("cohort_design.csv")]
    original_output = study.OUT
    try:
        study.OUT = directory
        result = study.classify_cohort(modified, design, protocol["trials"])
    finally:
        study.OUT = original_output
    assert result["available"]
    assert {r["subject"] for r in result["coverage"] if r["included"]} == set(chosen)
    assert all(r["common_valid_trials"] == 2 for r in result["coverage"] if r["included"])
    predictions = list(csv.DictReader((directory / "classification_predictions.csv").open()))
    for model in result["models"]:
        rr = [r for r in predictions if float(r["group_coupling"]) == model["group_coupling"]
              and int(r["gap_samples"]) == model["gap_samples"] and r["representation"] == model["representation"]]
        assert abs(roc_auc_score([int(r["group"]) for r in rr], [float(r["score"]) for r in rr]) - model["auc"]) < 1e-12
    result["sensitivity_protocol"] = manifest
    (directory / "classification_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def plot_calibration(summary):
    colors = {"signed": "#245d93", "envelope": "#a85a24"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for panel, coupling in zip(axes.flat[:3], (0., .35, 1.4)):
        for kind in ("signed", "envelope"):
            rows = sorted([r for r in summary if r["coupling"] == coupling and r["representation"] == kind and r["null_method"] == "oracle_neural"], key=lambda r:r["gap_seconds"])
            values, intervals = [], []
            for r in rows:
                if coupling == 0:
                    values.append(r["rejection_rate"])
                    intervals.append((r["ci95_low"], r["ci95_high"]))
                else:
                    values.append(r["operational_yield"])
                    intervals.append(clopper_pearson(r["rejected"], r["requested"]))
            vv = np.array([np.nan if v is None else v for v in values])
            low = [v - (lo if lo is not None else v) for v, (lo, _) in zip(vv, intervals)]
            high = [(hi if hi is not None else v) - v for v, (_, hi) in zip(vv, intervals)]
            panel.errorbar([r["gap_seconds"] for r in rows], 100 * vv,
                           yerr=100 * np.array([low, high]), fmt="o-", capsize=3,
                           color=colors[kind], label=kind.capitalize())
        panel.set_title("No direct neural edge" if coupling == 0 else f"Neural source coefficient {coupling}")
        panel.set_ylabel("False alarms / available (%)" if coupling == 0 else "Detected / requested (%)")
        panel.set_ylim((-1, 20) if coupling == 0 else (-2, 102))
        if coupling == 0:
            panel.axhline(5, color="0.4", ls="--", label="Nominal 5%")
        panel.legend(frameon=False, fontsize=8)
    panel = axes.flat[3]
    for kind in ("signed", "envelope"):
        rows = sorted([r for r in summary if r["coupling"] == 0 and r["representation"] == kind and r["null_method"] == "oracle_neural"], key=lambda r:r["gap_seconds"])
        panel.plot([r["gap_seconds"] for r in rows], [r["median_own_r2"] for r in rows], "o-", color=colors[kind], label=kind.capitalize())
    panel.set(title="Held-out own-target prediction · no direct edge", ylabel="Median target-only R²")
    panel.legend(frameon=False, fontsize=8)
    for panel in axes.flat:
        panel.set_xscale("log")
        panel.set_xticks([.04, .2, .48, 1., 2.], ["0.04", "0.20", "0.48", "1", "2"])
        panel.set_xlabel("Latest target/other-ROI history gap (seconds)")
        panel.spines[["top", "right"]].set_visible(False)
    fig.suptitle("HRF-like controls: signed HbO versus Hilbert amplitude", fontsize=14)
    fig.supxlabel("1351 samples at 25 Hz · fixed 11D KSG · known neural-law null · exact 95% intervals\nSource: timescale_comparison/calibration_records.csv · 2026-11-14 · offline processing", fontsize=8)
    fig.savefig(OUT / "cross_method_te_panel_timescale_calibration.png", dpi=180)
    plt.close(fig)


def plot_auc(classification, strict=False):
    colors = {"signed": "#245d93", "envelope": "#a85a24"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    for col, strength in enumerate((0., .35, 1.4)):
        panel = axes[0, col]
        for kind in ("signed", "envelope"):
            rows = sorted([r for r in classification["models"] if r["group_coupling"] == strength and r["representation"] == kind], key=lambda r:r["gap_seconds"])
            x = [r["gap_seconds"] for r in rows]
            y = np.array([r["auc"] for r in rows])
            panel.plot(x, y, "o-", color=colors[kind], label=kind.capitalize())
            panel.fill_between(x, [r["ci95_low"] for r in rows], [r["ci95_high"] for r in rows], color=colors[kind], alpha=.12)
        panel.axhline(.5, color="0.4", ls="--", label="Chance")
        panel.set(title="No group difference" if strength == 0 else f"Group1 coefficient {strength}; Group0 = 0", ylabel="Held-out subject AUC", ylim=(0, 1))
        panel.legend(frameon=False, fontsize=8)
        lower = axes[1, col]
        rows = sorted([r for r in classification["paired_auc_differences"] if r["group_coupling"] == strength], key=lambda r:r["gap_seconds"])
        x = [r["gap_seconds"] for r in rows]
        lower.plot(x, [r["signed_minus_envelope_auc"] for r in rows], "o-", color=colors["signed"])
        lower.fill_between(x, [r["ci95_low"] for r in rows], [r["ci95_high"] for r in rows], color=colors["signed"], alpha=.12)
        lower.axhline(0, color="0.4", ls="--")
        lower.set(ylabel="Paired AUC difference · signed − envelope", ylim=(-1, 1))
    for panel in axes.flat:
        panel.set_xscale("log")
        panel.set_xticks([.04, .2, .48, 1., 2.], ["0.04", "0.20", "0.48", "1", "2"])
        panel.set_xlabel("Latest history gap (seconds)")
        panel.spines[["top", "right"]].set_visible(False)
    fig.suptitle(("Exactly two common trials per subject" if strict else "Common available trials per subject") + " · three preset TE features", fontsize=14)
    source = "strict_two_trial_sensitivity/classification_summary.json" if strict else "classification_summary.json"
    fig.supxlabel("Fixed training/test subject split · 2000 paired stratified test-subject bootstrap intervals\nIntervals condition on fitted classifiers · Source: " + source + " · 2026-11-14", fontsize=8)
    filename = "cross_method_te_panel_timescale_auc_fixed_trials.png" if strict else "cross_method_te_panel_timescale_auc.png"
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)


def main():
    protocol = json.loads((OUT / "protocol.json").read_text())
    calibration, cohort = read("calibration_records.csv"), read("cohort_records.csv")
    classification = json.loads((OUT / "classification_summary.json").read_text())
    verification = audit(protocol, calibration, cohort, classification)
    strict_classification = strict_duration_sensitivity(cohort, protocol)
    verification.update(strict_two_trial_subjects=sum(r["included"] for r in strict_classification["coverage"]),
                        strict_two_trial_classifiers_verified=len(strict_classification["models"]))
    summary = summarize_calibration(calibration)
    for row in summary:
        lo, hi = clopper_pearson(row["rejected"], row["requested"])
        row.update(yield_ci95_low=lo, yield_ci95_high=hi)
    report = dict(protocol=protocol, verification=verification, calibration=summary,
                  fitted_null_diagnostics=fitted_diagnostics(calibration), classification=classification,
                  strict_two_trial_classification=strict_classification,
                  leakage_audit=read("leakage_audit.csv"),
                  primary_one_second_calibration=[r for r in summary if r["gap_samples"] == 25],
                  primary_one_second_auc=[r for r in classification["models"] if r["gap_samples"] == 25])
    (OUT / "study_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    plot_calibration(summary)
    plot_auc(classification)
    plot_auc(strict_classification, strict=True)
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
