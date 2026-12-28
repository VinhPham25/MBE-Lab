"""Audit frozen control outputs, paired decisions and publication-style figures."""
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

from injection.run_history_calibration import clopper_pearson
from injection.run_smooth_representation_controls import OUT, ROOT, summarize


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def paired_decisions(rows):
    groups = sorted({(r["law"], float(r["coupling"]), r["null_method"]) for r in rows})
    result = []
    for law, coupling, method in groups:
        subset = [r for r in rows if (r["law"], float(r["coupling"]), r["null_method"]) == (law, coupling, method)]
        seeds = sorted({int(r["seed"]) for r in subset})
        by_key = {(int(r["seed"]), r["representation"]): r for r in subset}
        counts = Counter()
        differences = []
        for seed in seeds:
            signed, envelope = [by_key[seed, kind] for kind in ("signed", "envelope")]
            if any(r["p_value"] == "" for r in (signed, envelope)):
                counts["unavailable_pair"] += 1
                continue
            a, b = [float(r["p_value"]) <= .05 for r in (signed, envelope)]
            counts["both" if a and b else "signed_only" if a else "envelope_only" if b else "neither"] += 1
            differences.append(int(a) - int(b))
        result.append(dict(law=law, coupling=coupling, null_method=method, requested_pairs=len(seeds),
                           available_pairs=len(differences),
                           both=counts["both"], signed_only=counts["signed_only"],
                           envelope_only=counts["envelope_only"], neither=counts["neither"],
                           unavailable_pairs=counts["unavailable_pair"],
                           paired_detection_difference=float(np.mean(differences)) if differences else None))
    return result


def parameter_diagnostics(rows):
    result = []
    for coupling in (0., .0015, .006):
        for method in ("reduced", "full_remove"):
            selected = [r for r in rows if r["law"] == "waveform" and float(r["coupling"]) == coupling
                        and r["representation"] == "signed" and r["null_method"] == method]
            params = [json.loads(r["null_parameters"]) for r in selected]
            result.append(dict(coupling=coupling, method=method, requested=len(params),
                               margin_passes=sum(p["spectral_radius"] < .995 for p in params),
                               radius_range=[min(p["spectral_radius"] for p in params), max(p["spectral_radius"] for p in params)],
                               median_radius=float(np.median([p["spectral_radius"] for p in params])),
                               median_residual_lag1=float(np.median([p["residual_lag1"] for p in params])),
                               median_sigma=float(np.median([p["sigma"] for p in params]))))
    return result


def audit(rows, report):
    protocol = report["protocol"]
    expected = (protocol["null_reps"] + 2 * protocol["power_reps"]) * 8
    assert len(rows) == expected, (len(rows), expected)
    keys = [(r["law"], int(r["seed"]), float(r["coupling"]), r["representation"], r["null_method"]) for r in rows]
    assert len(set(keys)) == len(keys), "Duplicate tests"
    assert summarize(rows) == report["calibration"], "Summary differs from records"
    for name, digest in protocol["source_hashes"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for row in rows:
        assert int(row["samples"]) == 1351 and int(row["aligned_rows"]) == 1026
        assert int(row["gap_samples"]) == 25 and int(row["joint_dimension"]) == 11
        valid = row["p_value"] != ""
        assert valid == (int(row["draws_valid"]) == protocol["draws"])
        if valid:
            p = float(row["p_value"])
            assert 1 / 40 <= p <= 1
            assert abs(p * 40 - round(p * 40)) < 1e-9
            assert row["reject_05"] == str(p <= .05)
        else:
            assert row["unavailable_reason"]
    # Common physical sampling/exclusion across strengths, representations and models.
    exclusion_groups = {}
    for row in rows:
        exclusion_groups.setdefault((row["law"], row["seed"]), set()).add(row["theiler_samples"])
    assert all(len(values) == 1 for values in exclusion_groups.values())
    for summary in report["calibration"]:
        expected_count = protocol["null_reps"] if summary["coupling"] == 0 else protocol["power_reps"]
        assert summary["requested"] == expected_count
    return dict(passed=True, test_records=len(rows),
                data_replicates=len({key[:3] for key in keys}),
                unique_tests=len(keys), source_hashes_verified=len(protocol["source_hashes"]),
                requested_draws_per_test=protocol["draws"],
                python_version=platform.python_version(), numpy_version=np.__version__, scipy_version=scipy.__version__,
                available_tests=sum(r["p_value"] != "" for r in rows),
                unavailable_reasons=dict(Counter(r["unavailable_reason"] for r in rows if r["unavailable_reason"])))


def figures(report):
    summaries = report["calibration"]
    labels = {"oracle": "Known-law oracle", "reduced": "Reduced fit", "full_remove": "Full fit, remove source"}
    methods = ("oracle", "reduced", "full_remove")
    colors = {"signed": "#245d93", "envelope": "#a85a24"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for row_index, law in enumerate(("waveform", "amplitude")):
        selected_methods = methods if law == "waveform" else ("oracle",)
        for col, coupling in enumerate((0., .006)):
            ax = axes[row_index, col]
            for index, kind in enumerate(("signed", "envelope")):
                data = [next(r for r in summaries if (r["law"], r["coupling"], r["representation"], r["null_method"]) == (law, coupling, kind, method)) for method in selected_methods]
                positions = np.arange(len(selected_methods)) + (-.12 if index == 0 else .12)
                # False alarms use available tests. Power uses requested tests.
                values = [r["rejection_rate"] if coupling == 0 else r["returned_detection_yield"] for r in data]
                intervals = [(r["ci95_low"], r["ci95_high"]) if coupling == 0 else (r["yield_ci95_low"], r["yield_ci95_high"]) for r in data]
                values = np.array([np.nan if x is None else x for x in values])
                low = [v - (lo if lo is not None else v) for v, (lo, _) in zip(values, intervals)]
                high = [(hi if hi is not None else v) - v for v, (_, hi) in zip(values, intervals)]
                ax.errorbar(positions, 100 * values, yerr=100 * np.array([low, high]),
                            fmt="o", color=colors[kind], capsize=4, label=kind.capitalize())
                for x, y, entry in zip(positions, values, data):
                    denominator = entry["available"] if coupling == 0 else entry["requested"]
                    label = f'{entry["rejected"]}/{denominator}'
                    if coupling and entry["available"] < entry["requested"]:
                        label += f'\navail {entry["available"]}/{entry["requested"]}'
                    ax.annotate(label, (x, 100 * y),
                                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
            ax.set_xticks(np.arange(len(selected_methods)), [labels[x] for x in selected_methods])
            ax.set_xlabel("Target-null generator")
            ax.set_ylabel("False alarms / available tests (%)" if coupling == 0 else "Detected / requested tests (%)")
            ax.set_title(f'{law.capitalize()} law · ' + ("no direct edge" if coupling == 0 else "direct coefficient 0.006"))
            upper = max(r["ci95_high"] or 0. for r in summaries if r["law"] == law and r["coupling"] == coupling)
            ax.set_ylim(-3, 106 if coupling else max(20, 105 * upper))
            if coupling == 0:
                ax.axhline(5, ls="--", color="0.45", label="Nominal 5%")
            ax.legend(fontsize=8, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("One-second-gap KSG controls: waveform versus Hilbert amplitude", fontsize=14)
    fig.supxlabel("1351 samples at 25 Hz · 11 dimensions · 39 draws · exact 95% binomial intervals\nSource: smooth_representation_controls/calibration_records.csv · 2026-11-14", fontsize=9)
    fig.savefig(OUT / "cross_method_te_panel_smooth_null_calibration.png", dpi=180)
    plt.close(fig)

    truth = read("waveform_population_cmi.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    couplings = [float(r["coupling"]) for r in truth]
    ax.plot(couplings, [float(r["waveform_cmi_nats"]) for r in truth], "o--", color="0.3", label="Population signed-waveform CMI")
    estimates = [next(r for r in summaries if r["law"] == "waveform" and r["coupling"] == b and r["representation"] == "signed" and r["null_method"] == "oracle")["median_observed"] for b in couplings]
    ax.plot(couplings, estimates, "o-", color=colors["signed"], label="Median signed KSG estimate")
    ax.set(xlabel="Direct source coefficient (latent AR equation)", ylabel="Conditional mutual information (nats)",
           title="Known waveform information versus the finite-sample estimate")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("1351 samples · 11D · gap 1 s · 100 null / 20 positive seeds\nSource: waveform_population_cmi.csv and calibration_records.csv · 2026-11-14", fontsize=8)
    fig.savefig(OUT / "cross_method_te_lines_smooth_population_bias.png", dpi=180)
    plt.close(fig)


def main():
    report = json.loads((OUT / "summary.json").read_text())
    rows = read("calibration_records.csv")
    verification = audit(rows, report)
    report["paired_decisions"] = paired_decisions(rows)
    report["smooth_stability_summary"] = parameter_diagnostics(rows)
    report["population_waveform_cmi"] = read("waveform_population_cmi.csv")
    ar1 = read("ar1_stability_audit.csv")
    report["ar1_stability_summary"] = [dict(
        method=method, requested=20,
        margin_passes=sum(r["passes_margin"] == "True" for r in ar1 if r["method"] == method),
        autoregression_range=[min(float(r["autoregression"]) for r in ar1 if r["method"] == method),
                              max(float(r["autoregression"]) for r in ar1 if r["method"] == method)],
        median_residual_lag1=float(np.median([float(r["residual_lag1"]) for r in ar1 if r["method"] == method])))
        for method in ("reduced", "full_remove")]
    report["data_diagnostics"] = []
    for law in ("waveform", "amplitude"):
        for coupling in (0., .0015, .006):
            selected = [r for r in rows if r["law"] == law and float(r["coupling"]) == coupling
                        and r["representation"] == "signed" and r["null_method"] == "oracle"]
            report["data_diagnostics"].append(dict(
                law=law, coupling=coupling, requested=len(selected),
                median_target_f95_hz=float(np.median([float(r["target_f95_hz"]) for r in selected])),
                exclusion_seconds_range=[min(int(r["theiler_samples"]) / 25 for r in selected),
                                         max(int(r["theiler_samples"]) / 25 for r in selected)],
                median_envelope_latent_amplitude_correlation=(float(np.median([float(r["envelope_latent_amplitude_correlation"]) for r in selected])) if law == "amplitude" else None)))
    report["verification"] = verification
    (OUT / "analysis_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    figures(report)
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
