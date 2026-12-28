"""Join, verify and plot the completed simulation investigation."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation.investigate_existing_benchmarks import BASE, OUT, csv_rows, guard, immutable, sha


def make_plots(legacy, audit, duration, screening):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = ["gc_stage_d", "gc_lagged", "method3_ng", "ng_free", "ng_free_cp2"]
    labels = ["Linear GC\nStage D", "Sparse\nconditional GC", "NG symbolic\nTE", "NG-free\nTE", "NG-free\nCP2 TE"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, mode in zip(axes, ("original", "matched_two_valid_trials")):
        for size, offset, color in (("1x", -.18, "#333333"), ("10x", .18, "#27628c")):
            if mode == "original":
                values = [legacy["cohort"][f"{size}/{m}/effect=1"]["auc_median"] for m in methods]
            else:
                values = [next(r["auc_median"] for r in audit["sensitivities"] if r["size"] == size and r["method"] == m and r["effect"] == 1. and r["aggregation"] == mode and r["feature_set"] == "all20") for m in methods]
            legend = ("13 subjects · median of 10 cohorts" if size == "1x" else "130 subjects · one cohort") if mode == "original" else ("12–13 retained · median of 10 cohorts" if size == "1x" else "128 retained · one cohort")
            ax.bar(np.arange(5) + offset, values, .32, color=color, label=legend)
        ax.axhline(.5, color="gray", lw=.7, ls="--")
        ax.set_xticks(range(5), labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title("Original saved LOSO" if mode == "original" else "Shared-fold audit · exactly two valid trials")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.set_xlabel("Connectivity feature method")
    axes[0].set_ylabel("Expert/Novice classification AUC · strong planted difference")
    fig.suptitle("More subjects helped linear GC; they did not rescue these TE features")
    fig.tight_layout()
    fig.savefig(OUT / "cross_method_te_panel_simulation_cohort_audit.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    rr = duration["results"]
    for row, gap in enumerate((1, 25)):
        for col, kind in enumerate(("signed", "envelope")):
            ax = axes[row, col]
            for depth, color in ((1, "#333333"), (2, "#27628c")):
                for direction, style in (("forward", "-"), ("reverse", "--")):
                    values = [next(r["te_median_change"] for r in rr if r["setting"] == "realistic" and r["samples"] == n and r["representation"] == kind and r["depth"] == depth and r["gap"] == gap and r["direction"] == direction) for n in (1351, 5000)]
                    ax.plot([54, 200], values, style, marker="o", color=color, label=f"{5*depth+1} dimensions · {direction}")
            ax.axhline(0, color="gray", lw=.7)
            ax.set_title(f"{kind.capitalize()} · {gap/25:g} s target-history gap")
            ax.set_ylabel("Median paired TE change (nats)")
            ax.set_xticks([54, 200])
            ax.set_xlabel("Evaluation recording length (seconds)")
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Longer windows give mixed improvements · 10 paired seeds · no significance/detection claim")
    fig.tight_layout()
    fig.savefig(OUT / "cross_method_te_panel_duration_dimension.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    groups = [(20, "clean"), (20, "realistic"), (120, "clean")]
    observed, capacity, bound = [], [], []
    for n, setting in groups:
        rows = [r for r in screening if r["nodes"] == n and r["setting"] == setting]
        total = sum(r["edges"] for r in rows)
        recall = sum(r["edges"] * r["observed_screen_recall"] for r in rows) / total
        observed.append(recall)
        capacity.append(sum(r["edges"] * r["top4_capacity_recall"] for r in rows) / total)
        bound.append(2 * recall / (1 + recall))
    ax.bar(np.arange(3) - .2, observed, .35, color="#333333", label="True edges actually retained")
    ax.bar(np.arange(3) + .2, capacity, .35, color="#27628c", label="Top-4 capacity with perfect ranking")
    ax.set_xticks(range(3), ["20 nodes · clean\n3 realizations", "20 nodes · realistic\n3 realizations", "120 nodes · clean\n2 realizations"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fraction of true neural edges retained")
    ax.set_xlabel("Network size and legacy noise setting")
    ax.set_title("Parent ranking discards most true edges before TE can assess them")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "group_te_bar_simulation_screening.png", dpi=170)
    plt.close(fig)


def main():
    protocol = guard()
    legacy = json.loads((BASE / "simulation_summary.json").read_text())
    audit = json.loads((OUT / "cohort_investigation_summary.json").read_text())
    duration = json.loads((OUT / "duration_dimension_summary.json").read_text())
    trace = json.loads((OUT / "mechanism_trace.json").read_text())
    missing = json.loads((OUT / "missing_trial_trace.json").read_text())
    replay = json.loads((OUT / "archive_auc_replay.json").read_text())
    rows = csv_rows(OUT / "duration_dimension_records.csv")
    assert len(rows) == 1280
    keys = [(r["seed"], r["setting"], r["coupling"], r["samples"], r["representation"], r["direction"], r["depth"], r["gap"]) for r in rows]
    assert len(set(keys)) == 1280
    exclusions = {}
    for r in rows:
        assert int(r["rows"]) == int(r["samples"]) - 325
        assert int(r["joint_dimension"]) == 5 * int(r["depth"]) + 1
        assert bool(r["te"]) != bool(r["te_reason"])
        key = (r["seed"], r["setting"])
        exclusions.setdefault(key, int(r["theiler"]))
        assert exclusions[key] == int(r["theiler"])
        if r["te"]:
            assert np.isfinite(float(r["te"])) and int(r["min_eligible"]) >= 4
    for path in (OUT / "duration_checkpoints").glob("*.json"):
        d = json.loads(path.read_text())
        assert d["source_target_counterfactual_verified"] and d["training_evaluation_different"]
    assert replay["models"] == 198 and replay["max_abs_error"] == 0
    sensitivity_rows = csv_rows(OUT / "cohort_sensitivities.csv")
    assert len(sensitivity_rows) == 1188
    for r in sensitivity_rows:
        values = json.loads(r["repeat_aucs"])
        assert len(values) == 10 and abs(np.mean(values) - float(r["auc"])) < 1e-12
    coverage = csv_rows(OUT / "cohort_trial_coverage.csv")
    assert len(coverage) == 780
    for r in coverage:
        assert (r["matched_two"] == "True") == (len(r["selected_trials"].split(";")) == 2)
    screen_groups = []
    for n, setting in ((20, "clean"), (20, "realistic"), (120, "clean")):
        rr = [r for r in trace["screening"] if r["nodes"] == n and r["setting"] == setting]
        total = sum(r["edges"] for r in rr)
        recall = sum(r["edges"] * r["observed_screen_recall"] for r in rr) / total
        capacity = sum(r["edges"] * r["top4_capacity_recall"] for r in rr) / total
        screen_groups.append(dict(nodes=n, setting=setting, realizations=len(rr), edges=total,
                                  weighted_recall=recall, weighted_capacity_recall=capacity,
                                  pooled_best_f1=2 * recall / (1 + recall)))
    edge_rows = csv_rows(BASE / "edges5/edge_recovery_per_realization.csv")
    assert len(edge_rows) == 80 and all(int(r.get("n_samples") or 1351) == 1351 for r in edge_rows)
    rank = [
        dict(finding="Weak TE feature sensitivity is not explained by small cohort size alone", status="strong evidence", evidence="130-subject strong-effect GC AUC .948 vs TE .505-.540; true-weight audit AUC .995"),
        dict(finding="Recent own-target history leaves very little residual variation", status="strong, question-dependent", evidence="Exact TE replay: own-history R2 .999762; ten-seed signed depth-2 40ms median R2 .999923"),
        dict(finding="Finite-sample/high-dimensional nonparametric estimation remains difficult", status="supported, not uniquely isolated here", evidence="Earlier known-CMI Gaussian dimension controls; current duration/dimension responses mixed and sometimes reverse-direction"),
        dict(finding="Ordinary averaging propagates one missing trial into an empty subject vector", status="confirmed implementation issue; not sufficient explanation", evidence="31-36/260 lost stored means; two-trial aggregation recovers 257-260/260 without restoring reliable TE classification"),
        dict(finding="Parent screening limits larger-network edge recovery", status="confirmed structural bottleneck", evidence="Retains 22% realistic-20-node / 27% clean-120-node edges; top-4 capacity about 96-98%"),
        dict(finding="Envelope removal, null-model repair, or CP compression alone will solve classification", status="not supported", evidence="Signed real-data comparison did not improve; cohort uses draws=0; NG and NG-free/CP2 remain weak"),
        dict(finding="Longer recordings or fewer history coordinates are an established fix", status="not established", evidence="200s improves some planted-edge responses but also reverse changes; lower dimension is not a consistent winner")]
    make_plots(legacy, audit, duration, trace["screening"])
    report = dict(protocol_sha256=sha(OUT / "protocol.json"), original_summary=legacy,
                  completeness=dict(cohort_chunks=60, feature_subjects_per_effect=260, independent_s1_cohorts_per_effect=10,
                                    independent_s2_cohorts_per_effect=1, saved_classification_models=198,
                                    edges5=dict(samples=1351, realizations_per_noise=10, rows=80),
                                    legacy_5000_sample_edge_run="Incomplete: log stopped at 8/20; no saved 5000-sample rows",
                                    scaling=dict(nodes20_clean=3, nodes20_realistic=3, nodes120_clean=2, nodes120_realistic=0),
                                    metadata_note="Legacy NPZ meta_json says n_expert=1/n_novice=1 because it copied a template graph call; actual arrays contain 140 Experts and 120 Novices"),
                  cohort_audit=audit, mechanism_trace=trace, missing_trial_trace=missing,
                  duration_diagnostic=duration, screening_groups=screen_groups, ranked_explanations=rank,
                  recommendation="Use linear GC as a predictive comparison baseline; repair research coverage handling and test measurement/history/estimator sensitivity before scaling TE cohorts or networks. Longer recordings and fewer histories need validation, not automatic promotion.",
                  limitations=["All new analyses are exploratory checks of existing simulations, not independent real-cohort replication.",
                               "Single 130-subject cohort per effect; CV repeats are not independent cohorts or power estimates.",
                               "Legacy and new effects use different nuisance seeds; changes across effect sizes are not paired causal estimates.",
                               "Planted group differences are linear and favor linear comparison methods; GC discrimination does not prove neural edge recovery.",
                               "Legacy source execution hashes are absent. Three TE methods replay exactly for one window; Stage D GC differs by 3.86e-4.",
                               "Observed TE, edge significance, neural graph recovery and group classification answer distinct questions."])
    immutable(OUT / "investigation_summary.json", report)
    immutable(OUT / "verification.json", dict(passed=True, main_source_hashes=len(protocol["source_hashes"]), input_hashes=len(protocol["input_hashes"]),
              saved_auc_models_reproduced=198, max_saved_auc_error=0., cohort_sensitivity_rows=1188,
              cohort_subject_coverage_rows=780, duration_unique_rows=1280, duration_available_rows=sum(bool(r["te"]) for r in rows),
              counterfactual_checkpoints=20, frozen_exclusion_groups=20, source_sha256=sha(__file__),
              artifacts={str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in ("verification.json", "completion_verification.json")}))
    print("PASS: 198 saved AUCs replay; 1188 cohort sensitivities; 1280 duration records; all frozen hashes checked.")


if __name__ == "__main__":
    main()
