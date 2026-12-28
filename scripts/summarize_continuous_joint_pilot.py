"""Publish the focused continuous-versus-NG pilot; no tuning or new inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnose_joint_envelope_te import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = json.loads((args.directory / "RESULTS.json").read_text())
    summary = result["summary"]
    for section in ("production_sha256", "research_sha256"):
        for source, expected in result["protocol"][section].items():
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
                raise ValueError("Frozen source mismatch: " + source)
    def row(case):
        return next(r for r in summary if r["case"] == case and r["source"] == 0 and r["target"] == 1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    modes = ("full", "pca2", "pca3")
    labels = ["NG method 3", "Continuous full", "Continuous PCA2", "Continuous PCA3"]
    quadratic = row("native_quadratic_edge")
    ax = axes[0, 0]
    ax.bar(labels, [quadratic["symbolic_oracle_p_le_05"], *[quadratic["modes"][m]["oracle_p_le_05"] for m in modes]], color="#33658a")
    ax.set(title="Known nonlinear positive-envelope edge", xlabel="Estimator / conditioner representation",
           ylabel="Raw pair p≤.05 detections (count / 5)", ylim=(0, 5.5))
    ax.tick_params(axis="x", rotation=12)
    ax.text(0, -.26, "Known target-law null; 39 draws; five cases do not establish power superiority.", transform=ax.transAxes, fontsize=8)
    variance = row("native_variance_common")
    ax = axes[0, 1]
    x = np.arange(4)
    ax.bar(x - .18, [variance["symbolic_method3_p_le_05"], *[variance["modes"][m]["method3_p_le_05"] for m in modes]], .35,
           label="Shared fitted method-3 null", color="#33658a")
    ax.bar(x + .18, [variance["symbolic_oracle_p_le_05"], *[variance["modes"][m]["oracle_p_le_05"] for m in modes]], .35,
           label="Exact conditional target law", color="#8c8c8c")
    ax.set(xticks=x, xticklabels=labels, title="Variance-common-cause null: conditioning matters",
           xlabel="Estimator / conditioner representation", ylabel="Raw pair positives (count / 5)", ylim=(0, 5.5))
    ax.tick_params(axis="x", rotation=12)
    ax.legend(fontsize=8)
    ax.text(0, -.26, "Underlying all-Z conditional transfer is zero; PCA truncation changes conditioning.", transform=ax.transAxes, fontsize=8)
    ax = axes[1, 0]
    x = np.arange(2)
    ax.bar(x - .18, [.5 * np.log(3.56), .67063], .35, color="#8c8c8c", label="Population scalar TE")
    ax.bar(x + .18, [row(c)["modes"]["full"]["median_cmi_nats"] for c in ("native_envelope_edge", "native_quadratic_edge")],
           .35, color="#33658a", label="Median full-continuous estimate")
    ax.set(xticks=x, xticklabels=["IID log-Gaussian edge", "Quadratic envelope edge"], title="Finite-sample bias remains substantial",
           xlabel="Known positive control", ylabel="Conditional information (nats)")
    ax.legend(fontsize=8)
    ax.text(0, -.23, "Full joint space: about 11 dimensions, roughly 1,050 rows per window.", transform=ax.transAxes, fontsize=8)
    ax = axes[1, 1]
    e = result["separate_conditioning_counterexample"]
    ax.bar(["Joint conditioning", "Sum of three singles", "Average of singles"],
           [e["joint_cmi_nats"] / np.log(2), e["sum_nats"] / np.log(2), e["average_nats"] / np.log(2)], color="#33658a")
    ax.set(title="Exact counterexample to bivariate reconciliation", xlabel="Conditional-information calculation",
           ylabel="Information (bits)", ylim=(0, 3.3))
    ax.text(0, -.23, "Aligned X=Y=A XOR B; independent C and target past. Correct joint answer: zero.", transform=ax.transAxes, fontsize=8)
    fig.suptitle("NG-free joint envelope TE: exploratory pilot", fontsize=16)
    fig.supxlabel("Source: seeds 12000–12004, independent training windows · 55 inputs, 70 selected pairs · no network calibration claims", fontsize=10)
    fig.savefig(args.directory / "continuous_joint_pilot_panel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    lines = ["# NG-free joint continuous TE: pilot report", "",
             "[Interpretation](../../../docs/TE_CONTINUOUS_JOINT_FINDINGS.md) · [Figure](continuous_joint_pilot_panel.png) · "
             "[Protocol](PROTOCOL.json) · [Full summary](RESULTS.json) · [Individual records](records.jsonl)", "",
             "55 windows, 70 selected pairs, full/PCA2/PCA3 joint conditioning; five realizations per case. "
             "39 target draws; minimum p=.025. Raw pair comparisons are exploratory, not graph decisions or error-rate certification.", ""]
    for r in summary:
        lines.append(f"## {r['case']}: {r['source']}→{r['target']}")
        oracle_n = r["modes"]["full"]["oracle_n"]
        known = f"; known target-law null {r['symbolic_oracle_p_le_05']}/{oracle_n}" if oracle_n else "; no known target-law comparator for this raw fixture"
        lines.extend(["", f"NG method 3 raw-pair positives: fitted null {r['symbolic_method3_p_le_05']}/{r['n']}" + known + ".", ""])
        for mode, v in r["modes"].items():
            known = f"; known-null p≤.05 {v['oracle_p_le_05']}/{v['oracle_n']}" if v["oracle_n"] else ""
            lines.append(f"- {mode}: available {v['available']}/{v['n']}; median CMI {v['median_cmi_nats']:.5f} nats; "
                         f"fitted-null p≤.05 {v['method3_p_le_05']}/{v['n']}" + known + ".")
        lines.append("")
    lines.extend(["Negative CMI estimates are retained finite-sample errors. Lower full-dimensional estimates alone do not prove successful conditioning. "
                  "PCA truncation loses information; the fitted target null can remain wrong after NG removal. Original mixed-driver increases are retained in the individual records.", ""])
    (args.directory / "REPORT.md").write_text("\n".join(lines))
    print(args.directory / "REPORT.md")


if __name__ == "__main__":
    main()
