"""Track 1 (Nov 9 next steps): can each connectivity method separate Experts from Novices?

Reanalysis of saved per-subject outputs (no TE is recomputed). Unit of inference = subject.

Pre-specified PRIMARY test per method: L2 logistic regression on the 20-connection vector,
'first' window strategy (first window of each trial, so window count does not track group),
ETE when the method has a surrogate baseline, else raw TE/GC. Leave-one-subject-out AUC with an
exact label-permutation p-value (all balanced relabelings), BH-FDR across methods.
Everything else (other strategies, feature sets, classifiers, window-level CV) is exploratory.

Controls:
  baseline_duration  mean trial duration + window count (expected to separate the groups)
  baseline_signal    per-ROI HbO variance and envelope mean on the same windows
  resid_duration     primary model with trial duration regressed out of every feature in-fold

Outputs: outputs/stage_e_transfer_entropy/expert-novice/group_discrimination/

Usage (from scripts/):
  OPENBLAS_NUM_THREADS=1 ../.venv/bin/python group_discrimination/run_discrimination.py --workers 8
  ... --smoke                     # 2 methods, 50 permutations, nothing frozen
  ... --tag stageb_fixed          # write to a sub-folder (sensitivity re-run after the Stage B fix)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from group_discrimination import classify as C  # noqa: E402
from group_discrimination import features as F  # noqa: E402

OUT = F.ROOT / "outputs/stage_e_transfer_entropy/expert-novice/group_discrimination"
N_SECONDARY_PERM = 200

# Presentation scope only; classification jobs and correction families are unchanged.
COMPARISON_FIGURE_METHODS = (
    "gc", "method3_ng", "ng_free", "ng_free_cp2", "ng_free_cp3",
    "ng_free_pca2", "ng_free_pca3",
)


def primary_measure(method):
    return "ete" if "ete" in F.METHODS[method][2] else "raw"


def build_jobs(methods, experts, novices, baseline_rows):
    """Each job: (key dict, X, y, classifier, perm spec, residualize)."""
    jobs = []
    durations = {}
    if baseline_rows is not None:
        for r in baseline_rows:
            durations[r["subject"]] = float(r["mean_trial_duration_s"])
    for method in methods:
        for measure in F.METHODS[method][2]:
            for strategy in F.STRATEGIES:
                V, y, ids = F.method_matrix(method, measure, strategy, experts, novices)
                if len(y) < 6 or len(np.unique(y)) < 2:
                    continue
                for fs in F.FEATURE_SETS:
                    X, _ = F.features_from_te20(V, fs)
                    X = C.usable_columns(X)
                    for clf in C.CLASSIFIERS:
                        primary = (measure == primary_measure(method) and strategy == "first"
                                   and fs == "te20" and clf == "logistic")
                        key = dict(method=method, label=F.METHODS[method][0], measure=measure,
                                   strategy=strategy, feature_set=fs, classifier=clf, control="none",
                                   primary=primary, n_expert=int(y.sum()), n_novice=int((y == 0).sum()))
                        jobs.append((key, X, y, clf, "exact" if primary else N_SECONDARY_PERM, False))
                        if primary and durations:
                            Xd = np.column_stack([X, [durations[s] for s in ids]])
                            jobs.append(({**key, "control": "resid_duration", "primary": False},
                                         Xd, y, clf, "exact", True))
    if baseline_rows is not None:
        for kind in ("duration", "signal"):
            for strategy in F.STRATEGIES:
                X, y, _, _ = F.baseline_matrix(baseline_rows, strategy, kind, experts, novices)
                key = dict(method=f"baseline_{kind}", label=f"Baseline: {kind}", measure="-",
                           strategy=strategy, feature_set=kind, classifier="logistic", control="baseline",
                           primary=False, n_expert=int(y.sum()), n_novice=int((y == 0).sum()))
                jobs.append((key, C.usable_columns(X), y, "logistic", "exact", False))
    return jobs


def run_job(key, X, y, clf, perm_spec, residualize, seed):
    if perm_spec == "exact":
        perms, exact = C.relabelings(y)
    else:
        perms, exact = C.relabelings(y, max_exact=0, n_random=int(perm_spec), seed=seed)
    res = C.classification_test(X, y, clf, perms, residualize=residualize)
    return {**key, **res, "exact_permutation": exact, "n_features": X.shape[1] - int(residualize)}


def omnibus_rows(methods, experts, novices):
    rows = []
    for method in methods:
        for measure in F.METHODS[method][2]:
            for strategy in F.STRATEGIES:
                V, y, _ = F.method_matrix(method, measure, strategy, experts, novices)
                if len(y) < 6:
                    continue
                perms, exact = C.relabelings(y)
                for fs in F.FEATURE_SETS:
                    X, _ = F.features_from_te20(V, fs)
                    r = C.omnibus_test(X, y, perms)
                    rows.append(dict(method=method, label=F.METHODS[method][0], measure=measure,
                                     strategy=strategy, feature_set=fs, n_expert=int(y.sum()),
                                     n_novice=int((y == 0).sum()), exact_permutation=exact, **r))
    return rows


def effect_rows(methods, experts, novices, n_boot):
    rows = []
    for method in methods:
        for measure in F.METHODS[method][2]:
            for strategy in ("first", "all"):
                V, y, _ = F.method_matrix(method, measure, strategy, experts, novices)
                if len(y) < 6:
                    continue
                for r in C.effect_sizes(V, y, F.LABELS, n_boot=n_boot):
                    rows.append(dict(method=method, label=F.METHODS[method][0], measure=measure,
                                     strategy=strategy, connection=r.pop("feature"), **r))
    return rows


def window_level_rows(methods, experts, novices, seed):
    """Exploratory: every window is a row; folds hold out a whole subject; subject weights equalized."""
    rows = []
    for method in methods:
        measure = primary_measure(method)
        X, y, groups = F.window_rows(method, measure, experts, novices)
        X = C.usable_columns(X)
        counts = {g: int(np.sum(groups == g)) for g in np.unique(groups)}
        weights = np.array([1.0 / counts[g] for g in groups])
        ys = C.subject_labels(y, groups)
        perms, _ = C.relabelings(ys, max_exact=0, n_random=N_SECONDARY_PERM, seed=seed)
        res = C.classification_test(X, y, "logistic", perms, groups=groups, sample_weight=weights)
        rows.append(dict(method=method, label=F.METHODS[method][0], measure=measure, strategy="all_windows",
                         n_windows=len(y), n_expert=int(ys.sum()), n_novice=int((ys == 0).sum()), **res))
    return rows


def agreement(effects, methods):
    from scipy.stats import spearmanr
    vec = {}
    for m in methods:
        meas = primary_measure(m)
        r = [x for x in effects if x["method"] == m and x["measure"] == meas and x["strategy"] == "first"]
        if len(r) == 20:
            vec[m] = np.array([x["cliffs_delta"] for x in r])
    names = list(vec)
    M = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            ok = np.isfinite(vec[a]) & np.isfinite(vec[b])
            if ok.sum() >= 5:
                M[i, j] = spearmanr(vec[a][ok], vec[b][ok]).statistic
    return names, M


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def classification_auc_figure(out, cls, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. LOSO AUC per method x strategy (te20, logistic, primary measure) + baselines
    order = [m for m in methods if m in COMPARISON_FIGURE_METHODS] + ["baseline_signal", "baseline_duration"]
    label = {m: F.METHODS[m][0] if m in F.METHODS else m.replace("_", ": ") for m in order}
    fig, ax = plt.subplots(figsize=(12.5, 0.55 * len(order) + 3.7))
    colors = {"all": "#9aa5b1", "first": "#17659c", "equal2": "#c8782a"}
    strategy_labels = {
        "all": "All available windows",
        "first": "First window of each trial (primary)",
        "equal2": "First window of trials 1 & 2",
    }
    for k, strategy in enumerate(F.STRATEGIES):
        for i, m in enumerate(order):
            if m.startswith("baseline"):
                r = [x for x in cls if x["method"] == m and x["strategy"] == strategy]
            else:
                r = [x for x in cls if x["method"] == m and x["measure"] == primary_measure(m)
                     and x["strategy"] == strategy and x["feature_set"] == "te20"
                     and x["classifier"] == "logistic" and x["control"] == "none"]
            if not r:
                continue
            r = r[0]
            yy = i + (k - 1) * 0.27
            auc = float(r["auc"])
            ax.barh(yy, auc, left=0, height=0.25, color=colors[strategy],
                    label=strategy_labels[strategy] if i == 0 else None)
            ax.plot([r["null_auc_95"]] * 2, [yy - 0.12, yy + 0.12], color="k", lw=1)
            star = "*" if r["p_auc"] <= 0.05 else ""
            ax.text(auc + 0.012, yy, f"{auc:.2f}{star}", va="center", fontsize=8)
    ax.axvline(0.5, color="k", lw=1, linestyle="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label[m] for m in order])
    ax.set_xlim(0, 1.05)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("AUC (higher = better ranking of Experts versus Novices)")
    ax.set_title("Expert vs Novice classification\n"
                 "20-connection features; logistic regression; leave-one-subject-out validation",
                 fontsize=13, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3,
              frameon=False, fontsize=9, columnspacing=1.5)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.25, right=0.96, top=0.91, bottom=0.27)
    fig.text(0.025, 0.165, "Why compare windows?", fontsize=10, weight="bold")
    fig.text(0.025, 0.137,
             "All: uses the most data, but longer tasks contribute more windows.", fontsize=10)
    fig.text(0.025, 0.112,
             "First per trial (primary): matches the 54-second segment per trial; trial counts can still differ.", fontsize=10)
    fig.text(0.025, 0.087,
             "Trials 1 & 2: targets two 54-second windows per subject, checking sensitivity to unequal recording time.", fontsize=10)
    fig.text(0.025, 0.052,
             "Dashed line: AUC 0.50 reference. Short black ticks: shuffled-label 95th percentile (not error bars).", fontsize=9)
    fig.text(0.025, 0.031,
             "* Unadjusted permutation p <= 0.05. ETE used where available; subjects and valid estimates vary by method.", fontsize=9)
    fig.savefig(out / "cross_method_te_bar_classification_auc.png", dpi=150)
    plt.close(fig)


def comparison_heatmaps(out, effects, names, M, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_methods = [m for m in methods if m in COMPARISON_FIGURE_METHODS]

    # 2. Cliff's delta heatmap (methods x connections), first-window strategy
    D = np.full((len(plot_methods), 20), np.nan)
    for i, m in enumerate(plot_methods):
        r = [x for x in effects if x["method"] == m and x["measure"] == primary_measure(m) and x["strategy"] == "first"]
        if len(r) == 20:
            D[i] = [x["cliffs_delta"] for x in r]
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(plot_methods) + 2))
    im = ax.imshow(D, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(20))
    ax.set_xticklabels([l.replace("-->", "\u2192") for l in F.LABELS], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(plot_methods)))
    ax.set_yticklabels([F.METHODS[m][0] for m in plot_methods], fontsize=8)
    fig.colorbar(im, ax=ax, label="Cliff's delta (Expert minus Novice)")
    ax.set_title("Per-connection Expert vs Novice effect size (first window per trial, ETE where available)")
    fig.tight_layout()
    fig.savefig(out / "cross_method_te_heatmap_effect_size.png", dpi=150)
    plt.close(fig)

    # 3. Method agreement on the effect-size pattern
    plot_indices = [i for i, m in enumerate(names) if m in COMPARISON_FIGURE_METHODS]
    plot_names = [names[i] for i in plot_indices]
    plot_agreement = M[np.ix_(plot_indices, plot_indices)]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(plot_agreement, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(plot_names)))
    ax.set_xticklabels([F.METHODS[m][0] for m in plot_names], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(plot_names)))
    ax.set_yticklabels([F.METHODS[m][0] for m in plot_names], fontsize=8)
    fig.colorbar(im, ax=ax, label="Spearman r between Cliff's delta vectors")
    ax.set_title("Do methods agree on which connections differ?")
    fig.tight_layout()
    fig.savefig(out / "cross_method_te_heatmap_method_agreement.png", dpi=150)
    plt.close(fig)

def figures(out, cls, effects, names, M, experts, novices, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classification_auc_figure(out, cls, methods)
    comparison_heatmaps(out, effects, names, M, methods)

    # 4. Per-subject global mean connectivity by group
    fig, axes = plt.subplots(2, (len(methods) + 1) // 2, figsize=(2.3 * ((len(methods) + 1) // 2), 6.5))
    for ax, m in zip(axes.ravel(), methods):
        V, y, _ = F.method_matrix(m, primary_measure(m), "first", experts, novices)
        with np.errstate(all="ignore"):
            g = np.nanmean(V, axis=1)
        data = [g[y == 1], g[y == 0]]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for k, (d, c) in enumerate(zip(data, ("#17659c", "#c8782a")), 1):
            ax.scatter(np.full(len(d), k) + np.linspace(-0.1, 0.1, len(d)), d, s=14, color=c, zorder=3)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Exp", "Nov"])
        ax.set_title(F.METHODS[m][0] + (" (ETE)" if primary_measure(m) == "ete" else ""), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(methods):]:
        ax.axis("off")
    fig.suptitle("Per-subject global mean connectivity (first window per trial)")
    fig.tight_layout()
    fig.savefig(out / "group_te_box_expert_vs_novice.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--methods", nargs="+", choices=list(F.METHODS), default=list(F.METHODS))
    ap.add_argument("--tag", help="write into group_discrimination/<tag>/")
    ap.add_argument("--short-channel-fix", action="store_true",
                    help="read the Stage B short-channel-fix tree (outputs/short_channel_fix/) and write there")
    ap.add_argument("--refresh-baseline", action="store_true")
    ap.add_argument("--no-baseline", action="store_true", help="skip FIF-based duration/signal baselines")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from the saved CSVs")
    args = ap.parse_args()
    global N_SECONDARY_PERM
    t0 = time.perf_counter()
    out = OUT / args.tag if args.tag else OUT
    if args.short_channel_fix:
        F.use_short_channel_fix_tree()
        out = F.BASELINE_CACHE.parent
    experts, novices = F.subjects()
    methods = [m for m in args.methods if m in F.METHODS]
    if args.smoke:
        methods, N_SECONDARY_PERM, args.boot = methods[:2], 20, 100
        out = OUT / "_smoke"
    out.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        import pandas as pd
        cls = pd.read_csv(out / "classification_subject_level.csv").to_dict("records")
        effects = pd.read_csv(out / "effect_sizes_per_connection.csv").to_dict("records")
        figures(out, cls, effects, *agreement(effects, methods), experts, novices, methods)
        return
    baseline = None if args.no_baseline else F.baseline_features(experts, novices, refresh=args.refresh_baseline)
    jobs = build_jobs(methods, experts, novices, baseline)
    if args.smoke:
        jobs = [j for j in jobs if j[0]["primary"] or j[0]["control"] != "none"][:6]
        jobs = [(k, X, y, c, 50 if p == "exact" else p, r) for k, X, y, c, p, r in jobs]
    print(f"{len(jobs)} classification jobs, {args.workers} workers")
    cls = Parallel(n_jobs=args.workers, verbose=0)(
        delayed(run_job)(*j, seed=i) for i, j in enumerate(jobs))
    prim = [r for r in cls if r["primary"]]
    for r, q in zip(prim, C.bh([r["p_auc"] for r in prim])):
        r["q_auc_fdr_bh_primary"] = float(q)
    write_csv(out / "classification_subject_level.csv", cls)
    omni = omnibus_rows(methods, experts, novices)
    write_csv(out / "omnibus_expert_vs_novice.csv", omni)
    effects = effect_rows(methods, experts, novices, args.boot)
    write_csv(out / "effect_sizes_per_connection.csv", effects)
    win = window_level_rows(methods, experts, novices, seed=1)
    write_csv(out / "classification_window_level.csv", win)
    names, M = agreement(effects, methods)
    write_csv(out / "method_agreement_effect_size.csv",
              [dict(method=a, **{b: M[i, j] for j, b in enumerate(names)}) for i, a in enumerate(names)])
    figures(out, cls, effects, names, M, experts, novices, methods)

    def pick(rows, **kw):
        return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]

    summary = dict(
        primary=[{k: r[k] for k in ("method", "measure", "n_expert", "n_novice", "auc", "balanced_accuracy",
                                    "p_auc", "q_auc_fdr_bh_primary")} for r in prim],
        resid_duration=[{k: r[k] for k in ("method", "measure", "auc", "p_auc")}
                        for r in pick(cls, control="resid_duration")],
        baselines=[{k: r[k] for k in ("method", "strategy", "auc", "balanced_accuracy", "p_auc")}
                   for r in cls if r["control"] == "baseline"],
        omnibus_primary=[{k: r[k] for k in ("method", "measure", "statistic", "p_value")}
                         for r in omni if r["strategy"] == "first" and r["feature_set"] == "te20"
                         and r["measure"] == primary_measure(r["method"])],
        n_exploratory_tests_p05=int(sum(1 for r in cls if not r["primary"] and r["control"] == "none"
                                        and r["p_auc"] <= .05)),
        n_exploratory_tests=int(sum(1 for r in cls if not r["primary"] and r["control"] == "none")),
        window_level=[{k: r[k] for k in ("method", "auc", "p_auc")} for r in win],
        elapsed_s=round(time.perf_counter() - t0, 1))
    (out / "discrimination_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("primary", "baselines")}, indent=1, default=float)[:4000])
    print(f"done in {summary['elapsed_s']} s -> {out}")


if __name__ == "__main__":
    main()
