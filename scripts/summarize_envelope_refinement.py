"""Publish frozen development/evaluation results and the candidate disposition."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnose_joint_envelope_te import ROOT, file_hashes
from validate_te_baseline import wilson


def assess(development, evaluation, records):
    failures = []
    unavailable = [r for result in records for r in result["pairs"] if r["model"] == "candidate" and not r["available"]]
    if unavailable:
        failures.append(f"Candidate inference unavailable in {len(unavailable)} fresh pair records.")
    pairs = evaluation["summary"]["pairs"]
    positive = next(r for r in pairs if r["case"] == "native_envelope_edge" and r["model"] == "candidate" and r["source"] == 0 and r["target"] == 1)
    if positive["p_le_05"] < 18:
        failures.append("Iid envelope positive control below 18/20 detections.")
    for row in pairs:
        if row["model"] == "candidate" and row["case"] in ("native_observed_common", "native_nonlinear_common", "native_variance_common"):
            if wilson(row["p_le_05"], row["n"])[0] > .05:
                failures.append(f"Supported common-cause null {row['case']} exceeds rejection boundary.")
    networks = evaluation["summary"]["networks"]
    for case in ("one_edge", "common_driver", "chain"):
        base = next(r for r in networks if r["case"] == case and r["model"] == "baseline")
        candidate = next(r for r in networks if r["case"] == case and r["model"] == "candidate")
        if base["true_positives"] / base["true_edges"] - candidate["true_positives"] / candidate["true_edges"] > .1 + 1e-12:
            failures.append(f"{case} loses more than ten percentage points of true-edge recovery.")
    return {"decision": "REJECTED" if failures else "REQUIRES_LARGER_CALIBRATION",
            "production_integration": False, "reasons": failures,
            "unavailable_records": unavailable,
            "larger_calibration": "Not run: predeclared early rejection condition met." if failures else "Pending; not certified.",
            "development_source_matches_evaluation": development["protocol"]["research_sha256"] == evaluation["protocol"]["research_sha256"]}


def figure(development, evaluation, checks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    p = evaluation["summary"]["pairs"]
    def pair(case, model):
        return next(r for r in p if r["case"] == case and r["model"] == model and r["source"] == 0 and r["target"] == 1)
    ax = axes[0, 0]
    native = pair("native_nonlinear_common", "baseline")
    candidate = pair("native_nonlinear_common", "candidate")
    ax.bar(["Baseline fitted null", "Combined candidate", "Exact target law"],
           [native["p_le_05"], candidate["p_le_05"], native["oracle_p_le_05"]], color=["#8c8c8c", "#33658a", "#8c8c8c"])
    ax.set(title="Known nonlinear envelope common-cause null", xlabel="Target-null method",
           ylabel="X→Y raw pair p≤.05 (count / 20)", ylim=(0, 21))
    ax.text(0, -.22, "Reference histories; true envelope conditional transfer is zero.", transform=ax.transAxes, fontsize=9)
    ax = axes[0, 1]
    cases = ["one_edge", "common_driver", "chain"]
    nets = evaluation["summary"]["networks"]
    x = np.arange(3)
    for offset, model, name, color in ((-.18, "baseline", "Frozen production baseline", "#8c8c8c"),
                                      (.18, "candidate", "Research candidate", "#33658a")):
        values = [next(r["exact_graphs"] for r in nets if r["case"] == c and r["model"] == model) for c in cases]
        ax.bar(x + offset, values, .35, color=color, label=name)
    ax.set(xticks=x, xticklabels=["Single edge", "Fork", "Chain"], title="Fresh full-network linear regression checks",
           xlabel="Fixture family", ylabel="Exact graphs after BH alpha=.05 (count / 20)", ylim=(0, 21))
    ax.legend(fontsize=8)
    ax.text(0, -.22, "All 20 directed edges tested; paired identical inputs.", transform=ax.transAxes, fontsize=9)
    ax = axes[1, 0]
    families = ["independent_ar", "independent_slow_ar", "native_arch_null"]
    groups = [next(r for r in checks["summary"] if r["case"] == c) for c in families]
    x = np.arange(3)
    ax.bar(x - .18, [r["medians"]["baseline_squared_residual_acf1"] for r in groups], .35, label="Baseline squared residual", color="#8c8c8c")
    ax.bar(x + .18, [r["medians"]["candidate_squared_innovation_acf1"] for r in groups], .35, label="Candidate squared standardized innovation", color="#33658a")
    ax.set(xticks=x, xticklabels=["Raw AR", "Raw slow AR", "Envelope ARCH"], title="Conditional-variance model check",
           xlabel="Independent-null fixture family", ylabel="Median lag-1 correlation (unitless)")
    ax.legend(fontsize=8)
    ax.text(0, -.22, "Model diagnostic only; reduced clustering does not certify p-values.", transform=ax.transAxes, fontsize=9)
    ax = axes[1, 1]
    native = pair("native_quadratic_edge", "baseline")
    candidate = pair("native_quadratic_edge", "candidate")
    x = np.arange(2)
    ax.bar(x - .18, [native["p_le_05"], native["p_le_0025"]], .35, label="Baseline", color="#8c8c8c")
    ax.bar(x + .18, [candidate["p_le_05"], candidate["p_le_0025"]], .35, label="Candidate", color="#33658a")
    ax.set(xticks=x, xticklabels=["Raw pair p≤.05", "Raw pair p≤.0025"], title="Known nonlinear positive-envelope edge",
           xlabel="Diagnostic pair threshold", ylabel="Detections (count / 20)", ylim=(0, 21))
    ax.legend(fontsize=8)
    ax.text(0, -.22, "Reference lag 25; scalar population TE ≈0.67063 nats (quadrature).", transform=ax.transAxes, fontsize=9)
    fig.suptitle("Envelope TE candidate: useful mechanism evidence, rejected for production", fontsize=15)
    fig.supxlabel("Source: fresh paired evaluation seeds 9000–9019 · separate training window per realization · 500 target draws", fontsize=10)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    development = json.loads((args.development / "RESULTS.json").read_text())
    evaluation = json.loads((args.evaluation / "RESULTS.json").read_text())
    checks = json.loads((args.evaluation / "model_checks/RESULTS.json").read_text())
    records = [json.loads(line) for line in (args.evaluation / "records.jsonl").read_text().splitlines()]
    for section in ("production_sha256", "research_sha256"):
        for source, expected in evaluation["protocol"][section].items():
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen source mismatch: {source}")
    outcome = assess(development, evaluation, records)
    outcome.update({"fresh_fixture_count": evaluation["fixture_count"],
                    "available_pair_records": evaluation["summary"]["available_pair_records"],
                    "pair_records": evaluation["summary"]["pair_records"],
                    "summary_script_sha256": file_hashes([Path(__file__).resolve()]),
                    "development_summary": development["summary"], "evaluation_summary": evaluation["summary"],
                    "model_checks": checks["summary"]})
    (args.evaluation / "DISPOSITION.json").write_text(json.dumps(outcome, indent=2) + "\n")
    figure(development, evaluation, checks, args.evaluation / "envelope_refinement_panel.png")
    lines = ["# Frozen envelope TE refinement: rejected candidate", "",
             f"Fresh evaluation: {evaluation['fixture_count']} windows, each with independent training; "
             f"{outcome['available_pair_records']}/{outcome['pair_records']} available pair records. "
             "All production/configuration and research-candidate hashes match the pre-evaluation freeze.", "",
             "**Decision: do not integrate the combined candidate.** " + outcome["larger_calibration"], "",
             "[Interpretation](../../../docs/TE_ENVELOPE_REFINEMENT_FINDINGS.md) · [Figure](envelope_refinement_panel.png) · "
             "[Protocol](PROTOCOL.json) · [Results](RESULTS.json) · [Pair/network records](records.jsonl) · "
             "[Disposition](DISPOSITION.json) · [Model checks](model_checks/RESULTS.json)", "",
             "## Fresh full-network checks", "",
             "All 20 directed edges; existing BH alpha=.05; learned histories. Twenty networks per family cannot certify a 5% false-network rate.", ""]
    for r in evaluation["summary"]["networks"]:
        lines.append(f"- {r['case']} / {r['model']}: exact {r['exact_graphs']}/{r['n']}; "
                     f"true edges {r['true_positives']}/{r['true_edges']}; extras {r['false_positives']}; "
                     f"unavailable {r['invalid_inference_edges']}; null gate {r['empty_network_5pct_gate']}.")
    lines.extend(["", "## Fresh selected-pair assays", "",
                  "These are raw pair thresholds, not graph decisions. Native observed/nonlinear/variance common causes and the native quadratic edge use equal diagnostic reference histories for both methods. Ordinary challenges use learned histories.", ""])
    for r in evaluation["summary"]["pairs"]:
        if r["source"] != 0 or r["target"] != 1:
            continue
        oracle = f"; exact conditional-target p≤.05 {r['oracle_p_le_05']}/{r['oracle_n']}" if r["oracle_n"] else ""
        lines.append(f"- {r['case']} / {r['model']}: available {r['available']}/{r['n']}; "
                     f"p≤.05 {r['p_le_05']}/{r['n']}; p≤.0025 {r['p_le_0025']}/{r['n']}; "
                     f"median ETE {r['median_ete_nats']:.5f} nats{oracle}.")
    lines.extend(["", "## Availability failures", ""])
    for r in outcome["unavailable_records"]:
        lines.append(f"- {r['case']}, seed {r['seed']}, {r['source']}→{r['target']}: {r['invalid_reason']}.")
    lines.extend(["", "## Model checks", "",
                  "One X→Y direction per realization; 100 draws. Correlations and 95% predictive-interval flags are descriptive, dependent checks, not calibrated goodness-of-fit tests. Availability can differ from the 500-draw edge tests.", ""])
    for r in checks["summary"]:
        m = r["medians"]
        lines.append(f"- {r['case']}: baseline squared residual ACF1 {m['baseline_squared_residual_acf1']:.4f}; "
                     f"candidate squared standardized innovation ACF1 {m['candidate_squared_innovation_acf1']:.4f}; "
                     f"candidate available {r['candidate_available']}/{r['n']}; "
                     f"target ACF25 outside intervals baseline {r['outside_intervals']['baseline']['target_acf25']}/{r['n']}, "
                     f"candidate {r['outside_intervals']['candidate']['target_acf25']}/{r['candidate_available']}.")
    lines.extend(["", "The development factors and all reverse/indirect pairs remain in the machine-readable artifacts. "
                  "No parameter was retuned after development or after fresh evaluation. The original 1,020-realization benchmark, its regressions, and its inconclusive calibration gates remain unchanged.", ""])
    (args.evaluation / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({k:outcome[k] for k in ("decision", "reasons", "larger_calibration")}, indent=2))
    print(args.evaluation / "REPORT.md")


if __name__ == "__main__":
    main()
