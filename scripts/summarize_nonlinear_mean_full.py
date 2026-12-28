"""Report the complete frozen mean-only test without changing the candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnose_joint_envelope_te import ROOT
from evaluate_nonlinear_mean_te import CASE_COUNTS, COMMON_CASES, CONNECTED_CASES, MODELS, NULL_CASES, SEED_START


def assemble(result, records):
    by_key = {(r["fixture"]["case"], r["fixture"]["seed"]): r for r in records}
    expected = {(case, seed) for case, n in CASE_COUNTS.items() for seed in range(SEED_START, SEED_START + n)}
    if set(by_key) != expected or len(records) != len(expected):
        raise ValueError("Incomplete/duplicate frozen cohort")
    if result["protocol"]["case_counts"] != CASE_COUNTS:
        raise ValueError("Protocol case counts differ from the completed runner")
    paired = []
    for case in CONNECTED_CASES:
        rows = [r for r in records if r["fixture"]["case"] == case]
        base_only = new_only = both = neither = 0
        for r in rows:
            values = {n["model"]: n["exact_graph"] for n in r["networks"]}
            a, b = values["baseline"], values["mean_only"]
            base_only += a and not b
            new_only += b and not a
            both += a and b
            neither += not a and not b
        paired.append({"case": case, "n": len(rows), "baseline_only_exact": base_only,
                       "mean_only_exact": new_only, "both_exact": both, "neither_exact": neither})
    summary = result["summary"]
    candidate_nulls = [r for r in summary["networks"] if r["case"] in NULL_CASES and r["model"] == "mean_only"]
    bad_common = [r for r in summary["pairs"] if r["case"] in COMMON_CASES and r["model"] == "mean_only"
                  and (r["p_le_05_wilson_95"][0] > .05 or r["available"] != r["n"])]
    unavailable = [r for record in records for r in record["pairs"] if not r["available"]]
    failures = [f"{r['case']}: network gate {r['empty_network_5pct_gate']}" for r in candidate_nulls
                if r["empty_network_5pct_gate"] != "PASS"]
    failures += [f"{r['case']}: supported conditional null has {r['p_le_05']}/{r['n']} raw-pair positives; Wilson interval {r['p_le_05_wilson_95']}." for r in bad_common]
    if unavailable:
        failures.append(f"{len(unavailable)} unavailable estimates across both methods.")
    return {"decision": "NOT_READY_FOR_PRODUCTION" if failures else "CALIBRATION_GATES_PASSED_RESEARCH_ONLY",
            "production_integration": False, "reasons": failures, "full_simulation_completed": True,
            "fixture_count": len(records), "summary": summary, "paired_graphs": paired,
            "unavailable_records": unavailable,
            "training_evaluation_hashes_distinct": all(r["fixture"]["training_sha256"] != r["fixture"]["evaluation_sha256"] for r in records)}


def render_figure(outcome, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    networks, pairs = outcome["summary"]["networks"], outcome["summary"]["pairs"]
    names = {"independent_white": "Raw white", "independent_ar": "Raw AR", "independent_slow_ar": "Raw slow AR",
             "native_envelope_null": "Envelope iid", "native_arch_null": "Envelope ARCH", "native_long_memory_null": "Envelope long AR"}
    ax = axes[0, 0]
    x = np.arange(len(NULL_CASES))
    for offset, model, label, color in ((-.14, "baseline", "Production baseline", "#8c8c8c"), (.14, "mean_only", "Mean-only candidate", "#33658a")):
        rows = [next(r for r in networks if r["case"] == case and r["model"] == model) for case in NULL_CASES]
        value = np.array([r["any_extra_rate"] * 100 for r in rows])
        interval = np.array([r["any_extra_wilson_95"] for r in rows]) * 100
        ax.errorbar(x + offset, value, yerr=np.vstack([value - interval[:, 0], interval[:, 1] - value]),
                    fmt="o", capsize=3, color=color, label=label)
    ax.axhline(5, color="black", ls="--", lw=1, label="5% gate")
    ax.set(xticks=x, xticklabels=[names[c] for c in NULL_CASES], ylabel="Networks with any false edge (%)",
           xlabel="Independent-null family", title="Full-network calibration: 95% Wilson intervals")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8)
    ax.text(0, -.27, "300 networks per family; all 20 edges; BH alpha=.05. Families remain separate.", transform=ax.transAxes, fontsize=8)
    ax = axes[0, 1]
    x = np.arange(3)
    oracle = [next(r for r in pairs if r["case"] == c and r["model"] == "baseline") for c in COMMON_CASES]
    new = [next(r for r in pairs if r["case"] == c and r["model"] == "mean_only") for c in COMMON_CASES]
    ax.bar(x - .18, [100 * r["p_le_05"] / r["n"] for r in new], .35, label="Mean-only candidate", color="#33658a")
    ax.bar(x + .18, [100 * r["oracle_p_le_05"] / r["oracle_n"] for r in oracle], .35, label="Exact conditional target law", color="#8c8c8c")
    ax.axhline(5, color="black", lw=1, ls="--", label="Nominal pair alpha=.05")
    ax.set(xticks=x, xticklabels=["Linear mean", "Nonlinear mean", "Variance driven"], ylabel="Raw pair p≤.05 (%)",
           xlabel="Observed-common-cause control", title="Known conditional nulls: 300 assays each")
    ax.legend(fontsize=8)
    ax.text(0, -.27, "Reference histories; raw pair rates are not the network false-edge gate.", transform=ax.transAxes, fontsize=8)
    ax = axes[1, 0]
    cases = ("one_edge", "common_driver", "chain", "native_envelope_edge")
    x = np.arange(len(cases))
    for offset, model, label, color in ((-.18, "baseline", "Baseline", "#8c8c8c"), (.18, "mean_only", "Mean-only", "#33658a")):
        rows = [next(r for r in networks if r["case"] == c and r["model"] == model) for c in cases]
        ax.bar(x + offset, [r["exact_graphs"] for r in rows], .35, label=label, color=color)
    ax.set(xticks=x, xticklabels=["Single edge", "Fork", "Chain", "Native iid edge"], ylabel="Exact graphs (count / 20)",
           xlabel="Connected fixture family", title="Paired graph recovery with learned histories", ylim=(0, 21))
    ax.legend(fontsize=8)
    ax.text(0, -.25, "Same inputs, representations and selected histories for both methods.", transform=ax.transAxes, fontsize=8)
    ax = axes[1, 1]
    cases = ("nonlinear_one_edge", "pca_common_driver", "envelope_modulated_edge", "native_quadratic_edge")
    x = np.arange(len(cases))
    for offset, model, label, color in ((-.18, "baseline", "Baseline", "#8c8c8c"), (.18, "mean_only", "Mean-only", "#33658a")):
        rows = [next(r for r in networks if r["case"] == c and r["model"] == model) for c in cases]
        ax.bar(x + offset, [r["exact_graphs"] for r in rows], .35, label=label, color=color)
    ax.set(xticks=x, xticklabels=["Raw quadratic", "Mixed driver", "Smooth envelope", "Native quadratic"], ylabel="Exact assessed graphs (count / 20)",
           xlabel="Challenge fixture family", title="Unresolved challenges and retained regressions", ylim=(0, 21))
    ax.legend(fontsize=8)
    ax.text(0, -.25, "Raw graphs after magnitudes retain estimand caveats. Mixed driver scores X↔Y only.", transform=ax.transAxes, fontsize=8)
    fig.suptitle("Frozen mean-only envelope TE: full paired validation", fontsize=16)
    fig.supxlabel("Source: 2,860 evaluation windows · seeds 11000–11299 by family · independent training · 500 target draws", fontsize=10)
    fig.savefig(output / "nonlinear_mean_full_panel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = json.loads((args.directory / "RESULTS.json").read_text())
    records = [json.loads(line) for line in (args.directory / "records.jsonl").read_text().splitlines()]
    if not result["production_unchanged"] or not result["candidate_unchanged"]:
        raise ValueError("Frozen sources not preserved")
    for section in ("production_sha256", "research_sha256"):
        for source, expected in result["protocol"][section].items():
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen source differs: {source}")
    outcome = assemble(result, records)
    outcome["report_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.directory / "DISPOSITION.json").write_text(json.dumps(outcome, indent=2) + "\n")
    render_figure(outcome, args.directory)
    lines = ["# Nonlinear-mean-only candidate: full frozen test", "",
             f"Disposition: **{outcome['decision']}**. Production is unchanged. "
             f"All {outcome['fixture_count']} evaluation windows and separate training windows completed; "
             f"available paired estimates {outcome['summary']['available_pair_records']}/{outcome['summary']['pair_records']}.", "",
             "[Interpretation](../../../docs/TE_NONLINEAR_MEAN_FULL_FINDINGS.md) · [Figure](nonlinear_mean_full_panel.png) · "
             "[Protocol](PROTOCOL.json) · [Results](RESULTS.json) · [Disposition](DISPOSITION.json) · [Raw records](records.jsonl)", "",
             "## Independent-network calibration", "",
             "All 20 edges with learned histories; BH alpha=.05. Wilson 95% intervals apply separately to each family. Missing inference makes the gate INVALID.", ""]
    for r in outcome["summary"]["networks"]:
        if r["case"] not in NULL_CASES:
            continue
        lo, hi = r["any_extra_wilson_95"]
        lines.append(f"- {r['case']} / {r['model']}: any false edge {r['any_extra_networks']}/{r['n']} "
                     f"({100*r['any_extra_rate']:.2f}%; interval {100*lo:.2f}–{100*hi:.2f}%); "
                     f"gate **{r['empty_network_5pct_gate']}**; unavailable edges {r['invalid_inference_edges']}.")
    lines.extend(["", "## Known observed-common-cause controls", "",
                  "Reference-history pair assays. Underlying envelope conditional transfer is zero. Raw pair p-values are not network FDR decisions; exact conditional-target draws use the same statistic. These controls do not validate physiological realism.", ""])
    for r in outcome["summary"]["pairs"]:
        if r["case"] not in COMMON_CASES:
            continue
        lo, hi = r["p_le_05_wilson_95"]
        lines.append(f"- {r['case']} / {r['model']}: p≤.05 {r['p_le_05']}/{r['n']} "
                     f"(interval {100*lo:.2f}–{100*hi:.2f}%); p≤.0025 {r['p_le_0025']}/{r['n']}; "
                     f"exact target-law p≤.05 {r['oracle_p_le_05']}/{r['oracle_n']}; available {r['available']}/{r['n']}.")
    lines.extend(["", "## Connected and challenge networks", "",
                  "All 20 p-values enter BH; only the original mixed driver's X↔Y links are assessed. Generating raw-signal graphs need not equal conditional graphs after Hilbert magnitudes. Delay error concerns generating direct edges only, identical choices across methods.", ""])
    for r in outcome["summary"]["networks"]:
        if r["case"] in NULL_CASES:
            continue
        lines.append(f"- {r['case']} / {r['model']}: exact {r['exact_graphs']}/{r['n']}; "
                     f"true edges {r['true_positives']}/{r['true_edges']}; extras {r['false_positives']}; "
                     f"unavailable {r['invalid_inference_edges']}; median generating-delay error {r['median_true_edge_delay_error']} samples.")
    lines.extend(["", "## Native quadratic reference-history assay", "",
                  "Same inputs as learned-history graphs; separate diagnostic lag-25 pair test, not another independent cohort or a graph decision.", ""])
    for r in outcome["summary"]["pairs"]:
        if r["case"] == "native_quadratic_edge" and r["scope"] == "reference_assay":
            lines.append(f"- {r['model']}: available {r['available']}/{r['n']}; p≤.05 {r['p_le_05']}/{r['n']}; p≤.0025 {r['p_le_0025']}/{r['n']}.")
    lines.extend(["", "## Candidate disposition and provenance", ""])
    lines.extend("- " + reason for reason in outcome["reasons"])
    lines.extend(["", "No parameters were retuned. No silent fallback or production integration occurred. Prior tests, smoke results, and the previous rejected candidate remain preserved. "
                  "All inputs have independent training hashes; both methods share each prepared input. Source hashes match the smoke freeze and pre-run protocol. "
                  "Statistical calibration is distinct from passing implementation tests.", ""])
    (args.directory / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps({"decision": outcome["decision"], "reasons": outcome["reasons"]}, indent=2))
    print(args.directory / "REPORT.md")


if __name__ == "__main__":
    main()
