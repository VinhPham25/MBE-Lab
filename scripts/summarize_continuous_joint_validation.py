"""Audit and report the frozen NG-free selected-pair validation without retuning."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from validate_te_baseline import wilson

NULL_CASES = {"native_observed_common", "native_nonlinear_common", "native_variance_common",
              "native_envelope_null"}
POSITIVE_CASES = {"native_envelope_edge", "native_quadratic_edge"}


def gate(positives, total, available):
    if available != total:
        return "INVALID"
    interval = wilson(positives, total)
    return "PASS" if interval[1] <= .05 else "FAIL" if interval[0] > .05 else "INCONCLUSIVE"


def audit_records(records, plan):
    actual = [(r["case"], r["seed"], r["n_samples"]) for r in records]
    expected = [tuple(task) for task in plan["tasks"]]
    if sorted(actual) != sorted(expected) or len(set(actual)) != len(actual):
        raise ValueError("Missing, duplicate, or unexpected evaluation windows")
    for record in records:
        if record["evaluation_sha256"] == record["training_sha256"]:
            raise ValueError("Training/evaluation input hashes match")
        case = record["case"]
        pairs = {(0, 1), (0, 2), (1, 2)} if case in ("chain", "common_driver") else (
            {(0, 1), (1, 0)} if case == "pca_common_driver" else {(0, 1)})
        actual_pairs = [(p["source"], p["target"]) for p in record["pairs"]]
        if set(actual_pairs) != pairs or len(actual_pairs) != len(pairs):
            raise ValueError("Missing or duplicate pair assessments")


def summaries(records):
    groups = defaultdict(list)
    for record in records:
        for pair in record["pairs"]:
            for null_name, estimate in pair["method3"].items():
                groups[(record["case"], record["n_samples"], pair["source"], pair["target"],
                        "method3", "embedded_symbolic", null_name)].append((estimate, estimate))
            for mode, endpoints in pair["continuous"].items():
                for endpoint, estimate in endpoints.items():
                    for null_name, null in estimate["nulls"].items():
                        groups[(record["case"], record["n_samples"], pair["source"], pair["target"],
                                mode, endpoint, null_name)].append((estimate, null))
                    # Missing observations must still contribute to denominators.
                    if not estimate["nulls"]:
                        for null_name in pair["method3"]:
                            groups[(record["case"], record["n_samples"], pair["source"], pair["target"],
                                    mode, endpoint, null_name)].append((estimate, {"available": False}))
    result = []
    for key, values in sorted(groups.items()):
        case, length, src, tgt, mode, endpoint, null_name = key
        valid = [(obs, null) for obs, null in values if obs["available"] and null["available"]
                 and np.isfinite(null.get("p_value", np.nan))]
        positives = sum(null["p_value"] <= .05 for _, null in valid)
        observations = [obs.get("observed", {}).get("cmi_nats", obs.get("raw_te", np.nan))
                        for obs, _ in values if obs["available"]]
        is_null = case in NULL_CASES
        result.append({"case": case, "n_samples": length, "source": src, "target": tgt,
                       "estimator": mode, "endpoint": endpoint, "null": null_name,
                       "interpretation": "known_envelope_null" if is_null else
                           "known_envelope_power" if case in POSITIVE_CASES else "raw_graph_diagnostic",
                       "total": len(values), "available": len(valid), "positives": positives,
                       "rate": positives / len(valid) if valid else None,
                       "wilson_95": wilson(positives, len(valid)) if valid else None,
                       "null_gate": gate(positives, len(values), len(valid)) if is_null else None,
                       "median_estimate_nats": float(np.median(observations)) if observations else None,
                       "median_null_mean_nats": float(np.median([
                           null.get("mean_nats", null.get("null_mean")) for _, null in valid])) if valid else None})
    return result


def gaussian_summary(records):
    groups = defaultdict(list)
    for record in records:
        groups[(record["window_samples"], record["mode"], record["endpoint"])].append(record)
    return [{"n_samples": length, "estimator": mode, "endpoint": endpoint,
             "n_realizations": len(rows), "aligned_rows": rows[0]["n_samples"],
             "joint_dimension": rows[0]["joint_dimension"], "population_nats": rows[0]["population_nats"],
             "mean_nats": float(np.mean([r["cmi_nats"] for r in rows])),
             "bias_nats": float(np.mean([r["cmi_nats"] - r["population_nats"] for r in rows])),
             "rmse_nats": float(np.sqrt(np.mean([(r["cmi_nats"] - r["population_nats"]) ** 2 for r in rows])))}
            for (length, mode, endpoint), rows in sorted(groups.items())]


def plot_report(output, summary, gaussian):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    modes = ("method3", "full", "pca2", "pca3")
    names = ("Method 3 (symbolic embedded)", "Full (scalar future)", "PCA2 (scalar future)", "PCA3 (scalar future)")
    colors = ("0.4", "tab:blue", "tab:orange", "tab:green")
    def select(case, mode, null, length=1351):
        return next(r for r in summary if r["case"] == case and r["n_samples"] == length
                    and r["estimator"] == mode and r["null"] == null
                    and r["endpoint"] in ("scalar_future", "embedded_symbolic"))
    for ax, cases, null, title in (
        (axes[0, 0], ("native_envelope_edge", "native_quadratic_edge"), "known_target_law", "Known-envelope power: target-law draws"),
        (axes[0, 1], ("native_nonlinear_common", "native_variance_common"), "method3_fitted", "Null rejections: fitted method-3 draws")):
        for i, (mode, name, color) in enumerate(zip(modes, names, colors)):
            rows = [select(case, mode, null) for case in cases]
            x = np.arange(len(cases)) + (i - 1.5) * .16
            ax.errorbar(x, [r["rate"] for r in rows], yerr=np.asarray([
                [r["rate"] - r["wilson_95"][0], r["wilson_95"][1] - r["rate"]] for r in rows]).T,
                fmt="o", color=color, capsize=2, label=name)
        ax.set_xticks(range(len(cases)), [c.removeprefix("native_").replace("_", " ") for c in cases])
        ax.set(title=title, ylabel="Fraction p ≤ .05 (95% Wilson interval)", ylim=(-.04, 1.08), xlabel="Native envelope control (1,351 samples)")
    ax = axes[1, 0]
    for mode, color in zip(modes[1:], colors[1:]):
        rows = [r for r in gaussian if r["estimator"] == mode and r["endpoint"] == "scalar_future"]
        ax.plot([r["aligned_rows"] for r in rows], [r["bias_nats"] for r in rows], "o-", label=mode, color=color)
    ax.axhline(0, color="0.5", linewidth=.8)
    ax.set(title="Gaussian reference: density-estimation bias", xlabel="Aligned samples", ylabel="Mean estimate − population CMI (nats)")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for mode, color in zip(modes[1:], colors[1:]):
        for null, style in (("known_target_law", "-"), ("method3_fitted", "--")):
            rows = [select("native_variance_common", mode, null, length) for length in (675, 1351, 2702)]
            ax.plot([r["n_samples"] for r in rows], [r["rate"] for r in rows], "o" + style,
                    color=color, label=f"{mode}: {'known law' if style == '-' else 'fitted'}")
    ax.set(title="Variance common cause: sample-size sensitivity", xlabel="Window samples (separate paths)", ylabel="Fraction p ≤ .05", ylim=(-.04, 1.04))
    ax.legend(fontsize=7, ncol=2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Frozen NG-free selected-pair validation; 39 draws; no network certification", fontsize=13)
    fig.savefig(output / "continuous_joint_validation_panel.png", dpi=160)
    plt.close(fig)


def write_report(output):
    output = Path(output)
    plan = json.loads((output / "PROTOCOL.json").read_text())
    records = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
    audit_records(records, plan)
    with tarfile.open(output / "source_snapshot.tar.gz") as archive:
        for name, expected in plan["source_sha256"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError(f"Source snapshot mismatch: {name}")
    summary = summaries(records)
    gaussian = gaussian_summary(json.loads((output / "gaussian_sensitivity.json").read_text()))
    report = {"phase": plan["phase"], "windows": len(records),
              "pair_assessments": sum(len(r["pairs"]) for r in records),
              "summary": summary, "gaussian_sensitivity": gaussian,
              "inference_scope": plan["inference_scope"]}
    (output / "RESULTS.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Frozen NG-free joint TE validation", "",
             f"Phase: {plan['phase']}. {report['windows']} windows; {report['pair_assessments']} selected pairs; {plan['draws']} target draws.", "",
             "Primary: scalar-future TE with full joint conditioning. Embedded-target CMI is a paired ablation; method 3 retains its frozen embedded-symbolic statistic.", "",
             "All inference below uses raw-pair p≤.05. No BH/full-network calibration is claimed. Wilson gates are per native null assay; missing inference is INVALID. PCA truncation changes the conditioning set, so null rejections can reflect lost confounder information.", "",
             "Known target-law controls isolate estimator/inference behavior under the specified synthetic law. Method-3 fitted-null results are diagnostics and do not certify a real-data conditional null.", "",
             "## Native-envelope controls at 1,351 samples", ""]
    for row in summary:
        if row["n_samples"] != 1351 or row["interpretation"] == "raw_graph_diagnostic" or row["endpoint"] == "embedded_target":
            continue
        interval = row["wilson_95"]
        ci = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "unavailable"
        lines.append(f"- {row['case']}, {row['estimator']}, {row['null']}: {row['positives']}/{row['available']} positives; "
                     f"{row['available']}/{row['total']} inference available; 95% Wilson {ci}"
                     + (f"; {row['null_gate']}" if row["null_gate"] else "") + ".")
    lines += ["", "## Bias and size sensitivity", "",
              "Gaussian population CMI = 0.5 log(3.56) ≈ 0.635 nats. Nuisance coordinates are independent; full joint dimension is 11 (scalar) or 12 (embedded). This checks density-estimation bias, not envelope calibration.", ""]
    for row in gaussian:
        if row["endpoint"] == "scalar_future":
            lines.append(f"- {row['estimator']}, window={row['n_samples']}, aligned={row['aligned_rows']}: "
                         f"mean={row['mean_nats']:.4f}, bias={row['bias_nats']:.4f}, RMSE={row['rmse_nats']:.4f} nats.")
    lines += ["", "All endpoint ablations, raw graph diagnostics, 675/2,702-sample envelope sensitivities, and inference distributions are retained in RESULTS.json and records.jsonl. Raw graphs need not remain conditional graphs after Hilbert magnitudes. These simulations begin at Stage E and do not validate preprocessing, physiology, or Expert–Novice differences.", "",
              "Smaller CMI and more positive tests alone do not establish better recovery. Production remains conditional_te_v3.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
    if plan["phase"] != "smoke":
        plot_report(output, summary, gaussian)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_report(parser.parse_args().output)
