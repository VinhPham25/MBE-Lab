"""Summarize a frozen paired diagnostic run without rerunning or tuning it."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from validate_te_toy import json_safe


def distribution(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return None
    return {"n": len(a), "median": float(np.median(a)), "q25": float(np.quantile(a, .25)),
            "q75": float(np.quantile(a, .75)), "min": float(a.min()), "max": float(a.max())}


def aggregate(result, records):
    networks = []
    for case in result["protocol"]["linear_network_cases"]:
        rows = [r for r in result["linear_networks"] if r["case"] == case]
        if rows:
            networks.append({"case": case, "n": len(rows), "exact_graphs": sum(r["exact_graph"] for r in rows),
                             **{k: sum(r[k] for r in rows) for k in
                                ("true_positives", "true_edges", "false_positives", "invalid_inference_edges")}})
    model_checks, drivers = [], []
    for case in result["protocol"]["cases"]:
        for regime in result["protocol"]["regimes"]:
            # One fixed direction per realization, not pseudoreplicated pairs.
            rows = [r for r in records if r["case"] == case and r["regime"] == regime and
                    r["source"] == 0 and r["target"] == 1 and "null_diagnostics" in r]
            if not rows:
                continue
            diagnostics = [r["null_diagnostics"] for r in rows]
            metrics = {key: distribution([r[key] for r in diagnostics]) for key in
                       ("residual_acf_1", "residual_acf_25", "squared_residual_acf_1", "reduced_in_sample_r2")}
            outside = {name: sum(d["bootstrap_checks"][name]["outside_interval"] for d in diagnostics)
                       for name in diagnostics[0]["bootstrap_checks"]}
            model_checks.append({"case": case, "regime": regime, "n": len(rows), "distributions": metrics,
                                 "ljung_box_25_p_le_05": sum(d["ljung_box_p"]["25"] <= .05 for d in diagnostics),
                                 "breusch_pagan_p_le_05": sum(d["breusch_pagan_p"] <= .05 for d in diagnostics),
                                 "outside_bootstrap_intervals": outside})
            recovery = [r["driver_recovery"] for r in rows if "driver_recovery" in r]
            if recovery:
                drivers.append({"case": case, "regime": regime, "n": len(recovery),
                                "r2": {k: distribution([r[k] for r in recovery]) for k in recovery[0]}})
    return {"linear_networks": networks, "model_checks": model_checks, "driver_recovery": drivers,
            "paired_summary": result["summary"], "runtime": result["runtime"],
            "available_pairs": sum(r["available"] for r in records), "pair_count": len(records),
            "fixture_count": result["fixture_count"],
            "diagnostic_errors": [{k: r.get(k) for k in ("case", "seed", "regime", "source", "target",
                                  "invalid_reason", "continuous_error", "null_diagnostic_error", "additional_diagnostic_error")}
                                  for r in records if not r["available"] or any(k in r for k in
                                  ("continuous_error", "null_diagnostic_error", "additional_diagnostic_error"))]}


def render_figure(summary, output, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    cases = ["nonlinear_one_edge", "envelope_modulated_edge", "native_envelope_edge"]
    labels = ["Quadratic raw signal", "Smooth envelope control", "IID envelope control"]
    rows = summary["paired_summary"]
    def row(case, regime):
        return next(r for r in rows if r["case"] == case and r["regime"] == regime and r["source"] == 0 and r["target"] == 1)
    x = np.arange(len(cases))
    ax = axes[0, 0]
    for offset, regime, label, color in ((-.18, "learned", "Training-selected histories", "#33658a"),
                                        (.18, "generating_lag_control", "Generating-lag control", "#8c8c8c")):
        ax.bar(x + offset, [row(c, regime)["pair_p_le_05"] for c in cases], .35, label=label, color=color)
    ax.set(xticks=x, xticklabels=labels, ylabel="Realizations with pair p ≤ .05 (count)",
           xlabel="Fixture family", title="Symbolic TE response to history control", ylim=(0, len(seeds) + 1))
    ax.legend(fontsize=9)
    ax.text(0, -.23, "Selected pairs only; these counts are not network FDR decisions.", transform=ax.transAxes, fontsize=9)
    ax = axes[0, 1]
    for offset, key, label, color in ((-.18, "continuous_pca_cmi_nats", "Continuous PCA histories", "#33658a"),
                                     (.18, "continuous_full_cmi_nats", "Full continuous histories", "#8c8c8c")):
        ax.bar(x + offset, [row(c, "generating_lag_control")["median"][key] for c in cases], .35, label=label, color=color)
    ax.axhline(0, color="black", lw=.5)
    ax.set(xticks=x, xticklabels=labels, ylabel="Median KSG conditional MI (nats)", xlabel="Fixture family",
           title="Continuous estimates at generating-time histories")
    ax.legend(fontsize=9)
    ax.text(0, -.23, "k=4; no temporal exclusion or continuous significance test.", transform=ax.transAxes, fontsize=9)
    ax = axes[1, 0]
    recovery = summary["driver_recovery"][0]["r2"]
    keys = ["signed_driver_from_signed_Z_linear_r2", "envelope_full_driver_envelope_quadratic_r2",
            "envelope_pca_driver_envelope_quadratic_r2", "envelope_symbols_driver_envelope_linear_r2"]
    ax.barh(["Signed G from signed Z", "Envelope G from full envelopes", "Envelope G from 2 PCs",
             "Envelope G from PC symbols"], [recovery[k]["median"] for k in keys], color="#33658a")
    ax.axvline(0, color="black", lw=.5)
    ax.set(xlabel="Median independent-window prediction R² (unitless)", ylabel="Prediction task / representation",
           title="Mixed-driver information recovery before and after magnitudes")
    ax.invert_yaxis()
    ax.text(0, -.21, "Targets differ: signed G vs envelope of G. Fixed ridge probes; no optimality claim.", transform=ax.transAxes, fontsize=9)
    ax = axes[1, 1]
    model_cases = ["independent_white", "independent_ar", "independent_slow_ar", "pca_common_driver", "native_envelope_null"]
    models = [next(r for r in summary["model_checks"] if r["case"] == c and r["regime"] == "learned") for c in model_cases]
    x = np.arange(len(model_cases))
    ax.bar(x - .18, [r["ljung_box_25_p_le_05"] for r in models], .35, label="Ljung–Box residual p ≤ .05", color="#33658a")
    ax.bar(x + .18, [r["breusch_pagan_p_le_05"] for r in models], .35, label="Breusch–Pagan p ≤ .05", color="#8c8c8c")
    ax.set(xticks=x, xticklabels=["White", "AR", "Slow AR", "Mixed driver", "IID envelope null"],
           ylabel="Realizations flagged (count)", xlabel="Fixture family",
           title="Reduced log-target model adequacy flags", ylim=(0, len(seeds) + 1))
    ax.legend(fontsize=8)
    ax.text(0, -.21, "One direction (X→Y) per realization; exploratory model checks, not edge tests.", transform=ax.transAxes, fontsize=9)
    fig.suptitle("Joint envelope TE: isolated diagnostics with frozen production settings", fontsize=16)
    fig.supxlabel(f"Source: paired diagnostic run · evaluation seeds {seeds[0]}–{seeds[-1]} · independent training per realization", fontsize=10)
    path = output / "joint_envelope_diagnostic_panel.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(summary, result, output):
    lines = ["# Joint envelope TE: diagnostic phase results", "",
             f"Frozen production revision conditional_te_v3; {summary['fixture_count']} independent evaluation windows, "
             f"each with its own training window. Symbolic inference available for {summary['available_pairs']}/{summary['pair_count']} paired records.", "",
             "Production source/config hashes were unchanged during the run. The earlier 1,020-realization benchmark remains incomplete; these diagnostics do not replace its confidence-interval gates.", "",
             "[Interpretation and next experiments](../../../docs/TE_DIAGNOSTIC_FINDINGS.md) · [Figure](joint_envelope_diagnostic_panel.png) · [Frozen protocol](PROTOCOL.json) · [Full results](RESULTS.json) · [Pair records](pairs.jsonl) · [Aggregates](SUMMARY.json)", "",
             "## Linear network regression controls", "",
             "These use all 20 directed edges and the existing BH alpha=.05 rule, with learned histories only.", ""]
    for r in summary["linear_networks"]:
        lines.append(f"- {r['case']}: {r['exact_graphs']}/{r['n']} exact graphs; {r['true_positives']}/{r['true_edges']} true edges, "
                     f"{r['false_positives']} extra edges, {r['invalid_inference_edges']} unavailable edges.")
    lines.extend(["", "## Matched history and representation controls", "",
                  "The following are selected-pair counts. p≤.05 and p≤.0025 are raw diagnostic thresholds, not network decisions. "
                  "KSG values are medians in nats on identical source/target histories, with continuous PCA or full conditioners. "
                  "No KSG p-values or temporal-neighbor exclusion are used. Generating lags are controls, not known conditional graphs after magnitudes.", ""])
    for r in summary["paired_summary"]:
        m = r["median"]
        if r["source"] != 0 or r["target"] != 1:
            continue
        metrics = f"symbolic ETE {m.get('ete_nats', float('nan')):.4f}; KSG PCA {m.get('continuous_pca_cmi_nats', float('nan')):.4f}, full {m.get('continuous_full_cmi_nats', float('nan')):.4f}"
        if "scalar_log_cmi_nats" in m:
            metrics += f"; scalar log KSG {m['scalar_log_cmi_nats']:.4f}"
        lag = f"; median generating-delay error {m['structural_lag_error_samples']:.0f} samples" if "structural_lag_error_samples" in m else ""
        lines.append(f"- {r['case']} / {r['regime']}: available {r['available']}/{r['n']}; "
                     f"p≤.05 {r['pair_p_le_05']}/{r['n']}, p≤.0025 {r['pair_p_le_0025']}/{r['n']}; {metrics}{lag}.")
    lines.extend(["", "## Mixed-driver representation probes", "",
                  "Fixed ridge predictors are fitted on training data and scored on independent data. The exact signed cancellation and the post-magnitude prediction tasks have different targets; weak probe R² does not prove zero information.", ""])
    for group in summary["driver_recovery"]:
        for name, d in group["r2"].items():
            lines.append(f"- {name}: median R² {d['median']:.4f}, IQR [{d['q25']:.4f}, {d['q75']:.4f}].")
    if "history_factorial" in summary:
        lines.extend(["", "## Post-hoc crossed source/conditioner history controls", "",
                      "These use the same frozen arrays, codebook, bootstrap seeds, and settings. The extension protocol was recorded after inspecting the main cohort. "
                      "It is attribution on diagnostic data, not a new held-out evaluation. Changing the source lag changes the temporal relation being tested; disappearance at lag 25 does not prove lag-1 dependence is false.", ""])
        for r in summary["history_factorial"]["summary"]:
            lines.append(f"- {r['case']} / {r['source']}→{r['target']} / {r['regime']}: "
                         f"p≤.05 {r['pair_p_le_05']}/{r['n']}, p≤.0025 {r['pair_p_le_0025']}/{r['n']}; "
                         f"median ETE {r['median']['ete_nats']:.4f} nats.")
    lines.extend(["", "## Reduced-target model checks", "",
                  "One fixed X→Y direction per realization. Model-check p-values and bootstrap interval flags are exploratory, dependent checks. "
                  "A misspecified reduced model on a true edge may simply omit the true source. Misfit on independent null families directly concerns null-model assumptions. "
                  "Bootstrap intervals use 100 targets; significance uses 500 targets.", ""])
    for r in summary["model_checks"]:
        if r["regime"] != "learned":
            continue
        d = r["distributions"]
        outside = r["outside_bootstrap_intervals"]
        lines.append(f"- {r['case']}: residual ACF1 {d['residual_acf_1']['median']:.3f}, "
                     f"squared-residual ACF1 {d['squared_residual_acf_1']['median']:.3f}; "
                     f"Ljung–Box(25) flags {r['ljung_box_25_p_le_05']}/{r['n']}, "
                     f"Breusch–Pagan flags {r['breusch_pagan_p_le_05']}/{r['n']}; "
                     f"target ACF1/ACF25/variance outside bootstrap intervals "
                     f"{outside['target_log_acf_1']}/{outside['target_log_acf_25']}/{outside['target_log_variance']} of {r['n']}.")
    lines.extend(["", "## Runtime and reproducibility", "", json.dumps(summary["runtime"]), "",
                  f"Diagnostic errors: {len(summary['diagnostic_errors'])}. Source/array hashes, all reverse/indirect pairs, "
                  "conditioner-dependence checks, and individual p-values are retained in the JSON artifacts.", "",
                  "Reproduce: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/diagnose_joint_envelope_te.py --output NEW_DIRECTORY`", "",
                  "Summarize: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/summarize_te_diagnostics.py data/simulated/te_diagnostic_phase`", "",
                  "No physiological, preprocessing, subject-group, or exact conditional-randomization validity claim follows from this diagnostic phase.", ""])
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = json.loads((args.directory / "RESULTS.json").read_text())
    records = [json.loads(line) for line in (args.directory / "pairs.jsonl").read_text().splitlines()]
    if not result["production_unchanged"]:
        raise ValueError("Run did not preserve production files")
    summary = aggregate(result, records)
    factorial_path = args.directory / "history_factorial/RESULTS.json"
    if factorial_path.exists():
        summary["history_factorial"] = json.loads(factorial_path.read_text())
    summary["summary_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.directory / "SUMMARY.json").write_text(json.dumps(json_safe(summary), indent=2) + "\n")
    render_figure(summary, args.directory, result["protocol"]["seeds"])
    write_report(summary, result, args.directory)
    print(args.directory / "REPORT.md")


if __name__ == "__main__":
    main()
