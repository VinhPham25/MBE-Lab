"""Diagrams and existing-result plots for the condensed NG/continuous TE brief.

Reads completed validation artifacts only; does not simulate or estimate TE.
"""
from pathlib import Path
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

import sys

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from te_plots import plot_te_toy_f1 as f1mod

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures/te_pipeline_comparison"
INK, BORDER, LIGHT, BLUE = "#172b3a", "#687987", "#f2f4f6", "#dcebf5"


def diagram(title, size=(15, 10)):
    fig = plt.figure(figsize=size, facecolor="white")
    ax = fig.add_axes([.03, .08, .94, .79])
    ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01))
    ax.axis("off")
    fig.text(.035, .95, title, fontsize=20, weight="bold", color=INK)
    return fig, ax


def box(ax, x, y, w, h, title, body, blue=False, width=42):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.007,rounding_size=.012",
                               facecolor=BLUE if blue else LIGHT, edgecolor=BORDER, linewidth=1))
    ax.text(x+w/2, y+h*.79, title, ha="center", va="center", fontsize=12, weight="bold", color=INK)
    wrapped = "\n".join(textwrap.fill(line, width) for line in body.split("\n"))
    ax.text(x+w/2, y+h*.39, wrapped, ha="center", va="center", fontsize=11, linespacing=1.35, color=INK)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=BORDER, linewidth=1.3))


def save(fig, stem):
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=160)
    plt.close(fig)


def flow():
    fig, ax = diagram("How the data become a transfer-entropy estimate")
    fig.text(.035, .905, "Same scientific question: does source history add target information beyond target past and the other three regions?", fontsize=11, color=BORDER)
    box(ax, .01, .81, .27, .17, "1. Five ROI recordings", "Five ordered numerical time series; 1,351 samples each in the main toy tests", width=37)
    box(ax, .36, .81, .27, .17, "2. Hilbert envelopes", "Amplitude at each time; then normalization. Values remain continuous.", width=37)
    box(ax, .71, .81, .28, .17, "3. Aligned histories", "Two-coordinate embeddings; align source and conditioner histories relative to target time", width=39)
    arrow(ax, (.285, .895), (.35, .895))
    arrow(ax, (.635, .895), (.70, .895))
    ax.text(.25, .72, "NG PIPELINE", fontsize=14, weight="bold", color=INK, ha="center")
    ax.text(.75, .72, "FULL NG-FREE PIPELINE", fontsize=14, weight="bold", color=INK, ha="center")
    arrow(ax, (.85, .80), (.75, .665))
    arrow(ax, (.82, .80), (.25, .665))
    box(ax, .02, .47, .46, .19, "4. Replace coordinates with categories", "Source, target state, own-past state: NG labels\nOther-region histories: six values → two PCA scores → two binned labels", width=58)
    box(ax, .52, .47, .46, .19, "4. Keep continuous coordinates", "Source history: 2; target now: 1; target past: 2\nOther-region histories: 6 directions retained\nTraining-based scaling; no categorical bins", blue=True, width=60)
    arrow(ax, (.25, .46), (.25, .405))
    arrow(ax, (.75, .46), (.75, .405))
    box(ax, .02, .225, .46, .17, "5. One row = five category IDs", "[source, target, target past, PC1 bin, PC2 bin]\nCount recurring combinations of these labels", width=61)
    box(ax, .52, .225, .46, .17, "5. One row = 11 numerical coordinates", "Find the fourth nearest eligible full-space observation; count neighbors in context, source+context, and target+context", blue=True, width=61)
    arrow(ax, (.25, .215), (.25, .16))
    arrow(ax, (.75, .215), (.75, .16))
    box(ax, .02, .01, .46, .14, "6. Joint symbolic TE", "Average log conditional-frequency ratios", width=60)
    box(ax, .52, .01, .46, .14, "6. Joint continuous CMI / TE", "Average corrected local-neighborhood contributions", blue=True, width=60)
    fig.text(.035, .025, "Training is a separate contiguous window. Full continuous conditioning rotates/scales the six conditioner directions without truncating them.\nNG uses an embedded target state; continuous primary uses a scalar target. A matched embedded-target comparison is also retained.", fontsize=10, color=INK, linespacing=1.5)
    save(fig, "01_information_flow")


def significance():
    fig, ax = diagram("A TE score is followed by a separate significance test", size=(15, 7))
    fig.text(.035, .905, "The fitted target model is different from the NG codebook or nearest-neighbor information estimator.", fontsize=11, color=BORDER)
    box(ax, .01, .65, .27, .28, "Actual evaluation window", "Original X, Y, and three conditioner recordings; fixed training representations", width=37)
    box(ax, .36, .65, .27, .28, "Fit a source-exclusion model", "Predict target log-envelope from its own past and all continuous conditioner histories; exclude direct source terms", width=37)
    box(ax, .71, .65, .28, .28, "Generate alternative targets", "Keep X and conditioners fixed. Simulate new Y paths with resampled residual blocks.", width=38)
    arrow(ax, (.285, .79), (.35, .79))
    arrow(ax, (.635, .79), (.70, .79))
    box(ax, .36, .20, .27, .28, "Compare TE scores", "Observed TE vs surrogate TE distribution → p-value → flag if p ≤ .05 in selected-pair assays", width=37)
    box(ax, .71, .20, .28, .28, "Recalculate surrogate TE", "Rebuild simulated target-now and target-past. Reuse fixed representations and the same estimator.", width=38)
    arrow(ax, (.85, .64), (.85, .49))
    arrow(ax, (.70, .34), (.635, .34))
    arrow(ax, (.145, .64), (.145, .49))
    arrow(ax, (.285, .34), (.35, .34))
    box(ax, .01, .20, .27, .28, "Observed TE score", "Apply the symbolic or continuous estimator to the original recording. This supplies one score, not a significance decision.", blue=True, width=37)
    fig.text(.035, .025, "Target model: production NG uses a linear mean; Method 3 adds a nonlinear conditioner mean; fitted NG-free comparisons reuse Method-3 draws.\nKnown target-law draws are a separate synthetic reference. Latest comparison: 39 draws per pair. Significance does not establish causality.", fontsize=10, color=INK, linespacing=1.5)
    save(fig, "02_significance_flow")


def results():
    path = ROOT / "data/simulated/te_continuous_joint_validation/RESULTS.json"
    report = json.loads(path.read_text())
    def get(case, method):
        return next(r for r in report["summary"] if r["case"] == case and r["n_samples"] == 1351
                    and r["estimator"] == method and r["null"] == "known_target_law"
                    and r["endpoint"] == ("embedded_symbolic" if method == "method3" else "scalar_future"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)
    methods = ("method3", "full")
    colors = ("0.45", "#17659c")
    for ax, cases, labels, title in (
        (axes[0], ("native_envelope_edge", "native_quadratic_edge"), ("Simple edge", "Quadratic edge"), "Known positive envelopes: detections"),
        (axes[1], ("native_observed_common", "native_nonlinear_common", "native_variance_common", "native_envelope_null"), ("Linear\ncommon cause", "Nonlinear\ncommon cause", "Variance\ncommon cause", "Independent\nnull"), "Known envelope nulls: false flags")):
        for offset, method, color, label in zip((-.17, .17), methods, colors, ("NG: Method 3", "NG-free: full")):
            rows = [get(case, method) for case in cases]
            values = [r["positives"] for r in rows]
            x = np.arange(len(cases)) + offset
            ax.bar(x, values, width=.31, color=color, label=label)
            for xx, yy in zip(x, values):
                ax.text(xx, yy+.35, str(yy), ha="center", fontsize=10)
        ax.set_xticks(range(len(cases)), labels, fontsize=9)
        ax.set(title=title, ylabel="Flagged realizations out of 20", xlabel="Synthetic envelope control", ylim=(0, 23))
        ax.legend(fontsize=8)
    ax = axes[2]
    rows = [r for r in report["gaussian_sensitivity"] if r["estimator"] == "full" and r["endpoint"] == "scalar_future"]
    ax.plot([r["n_samples"] for r in rows], [r["mean_nats"] for r in rows], "o-", color=colors[1], label="Full continuous mean")
    ax.axhline(rows[0]["population_nats"], color="0.45", linestyle="--", label="Known truth: 0.635 nats")
    ax.set(title="Information magnitude remains biased", xlabel="Window length (samples)", ylabel="Conditional information (nats)", ylim=(0, .73))
    ax.set_xticks([675, 1351, 2702])
    ax.legend(fontsize=8)
    fig.suptitle("Latest paired study: NG-free power gain, but unresolved null calibration and bias", fontsize=15)
    fig.supxlabel("Source: frozen continuous validation; positive/null controls use known-law draws, raw-pair p ≤ .05, n=20 each.\nGaussian cells: 20 realizations each. Bars are counts, not confidence intervals; no full-network calibration is claimed.", fontsize=9)
    save(fig, "03_toy_results")


def f1_table(ax):
    """Pooled TP/FP/FN/TN, precision, recall, F1 over the selected pairs plotted above."""
    methods = f1mod.available_methods()  # frozen two (+ PCA controls and CP arms once CP toy records exist)
    rows = f1mod.load(methods)
    cells, colors = [], []
    for scope, keep in (("All 8 scenarios", lambda r: True),
                        ("Excluding 8 (mixed driver)", lambda r: r["case"] != f1mod.CHALLENGE)):
        for method, name, _ in methods:
            sel = [r for r in rows if r["method"] == method and keep(r)]
            c = f1mod.confusion(sel)
            lo, hi = f1mod.bootstrap_f1(sel)
            cells.append([scope, name, c["TP"], c["FP"], c["FN"], c["TN"],
                          f"{c['precision']:.2f}", f"{c['recall']:.2f}", f"{c['specificity']:.2f}",
                          f"{c['F1']:.2f}  ({lo:.2f}-{hi:.2f})"])
            colors.append("white" if method == "method3" else BLUE if method == "full"
                          else "#fdeee3" if method.startswith("cp") else "#eef3f7")
    cols = ["Scope", "Method", "TP", "FP", "FN", "TN", "Precision", "Recall", "Specificity", "F1 (95% bootstrap CI)"]
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center",
                     colWidths=(.16, .20, .05, .05, .05, .05, .08, .08, .09, .17))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.9 if len(methods) <= 2 else 1.55)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        if r == 0:
            cell.set_facecolor(LIGHT)
            cell.set_text_props(weight="bold", color=INK)
        else:
            cell.set_facecolor(colors[r-1])
    ax.set_title("Pooled detection accuracy over all plotted pairs (13 pairs x 10 realizations = 130 decisions; positive = planted raw edge)",
                 fontsize=11, color=INK, pad=2)


def original_toy_results():
    """Show each selected assessment in the eight original raw-signal fixtures."""
    report = json.loads((ROOT / "data/simulated/te_continuous_joint_validation/RESULTS.json").read_text())
    scenarios = (
        ("independent_white", "Independent white noise", ((0, 1),)),
        ("independent_ar", "Independent AR noise", ((0, 1),)),
        ("independent_slow_ar", "Independent slow AR noise", ((0, 1),)),
        ("one_edge", "One directed edge", ((0, 1),)),
        ("common_driver", "Common-driver fork", ((0, 1), (0, 2), (1, 2))),
        ("chain", "Chain", ((0, 1), (1, 2), (0, 2))),
        ("nonlinear_one_edge", "Quadratic raw-signal edge", ((0, 1),)),
        ("pca_common_driver", "Mixed-driver challenge", ((0, 1), (1, 0))),
    )
    captions = {
        "independent_white": "All regions are unrelated white-noise signals, with no temporal memory or cross-region links. Tests whether a connection is flagged when none is present.",
        "independent_ar": "Each region depends on its own previous value (AR coefficient 0.8), but regions do not drive one another. Tests whether signal memory alone produces false flags.",
        "independent_slow_ar": "Independent regions have stronger persistence (AR coefficient 0.98), creating slowly changing signals. Tests false flags when successive observations are highly similar.",
        "one_edge": "X drives Y after 25 samples (one second), with no other planted cross-region links. Tests detection of a simple directed relationship.",
        "common_driver": "X drives both Y and Z1 after 25 samples; there is no direct Y → Z1 term. Tests the shared-source pattern and flags between the two driven regions.",
        "chain": "X drives Y, and Y drives Z1, each after 25 samples. X reaches Z1 indirectly through Y. Tests direct links and whether conditioning accounts for the intermediate region.",
        "nonlinear_one_edge": "Y depends on the square of X from 25 samples earlier, plus its own memory and noise. Tests a nonlinear relationship that a straight-line association can miss.",
        "pca_common_driver": "X and Y share driver G. Conditioners Z1 = U + 0.15G and Z2 = U − 0.15G mix it with stronger nuisance U. Tests whether joint conditioning retains the weak shared-driver information.",
    }
    names = {0: "X", 1: "Y", 2: "Z1"}
    colors = ("0.45", "#17659c")
    many = len(f1mod.available_methods()) > 2
    fig = plt.figure(figsize=(14, 25 if many else 22), constrained_layout=True)
    grid = fig.add_gridspec(5, 2, height_ratios=(1, 1, 1, 1, 1.15 if many else .5))
    plotted = []
    legend_handles = None
    first_ax = None
    for index, (case, title, pairs) in enumerate(scenarios, 1):
        cell = grid[(index-1)//2, (index-1)%2].subgridspec(2, 1, height_ratios=(1, .25))
        ax = fig.add_subplot(cell[0])
        if first_ax is None:
            first_ax = ax
        caption_ax = fig.add_subplot(cell[1])
        caption_ax.axis("off")
        caption_ax.text(0, .95, textwrap.fill(captions[case], width=84),
                        transform=caption_ax.transAxes, ha="left", va="top",
                        fontsize=9.5, color=INK, linespacing=1.35)
        for offset, method, color, label in zip((-.17, .17), ("method3", "full"), colors,
                                               ("NG: Method 3", "NG-free: full (scalar target)")):
            rows = []
            for source, target in pairs:
                matches = [r for r in report["summary"] if r["case"] == case
                           and r["n_samples"] == 1351 and r["source"] == source
                           and r["target"] == target and r["estimator"] == method
                           and r["null"] == "method3_fitted"
                           and r["endpoint"] == ("embedded_symbolic" if method == "method3" else "scalar_future")]
                if len(matches) != 1:
                    raise ValueError(f"Missing or duplicate plotted assessment: {case}, {source}, {target}, {method}")
                row = matches[0]
                if row["available"] != row["total"] or row["total"] != 10:
                    raise ValueError(f"Expected complete 10-realization inference: {case}, {method}")
                rows.append(row)
                plotted.append(row)
            x = np.arange(len(pairs)) + offset
            values = [row["positives"] for row in rows]
            ax.bar(x, values, width=.31, color=color, label=label)
            for xx, row in zip(x, rows):
                ax.text(xx, row["positives"] + .20, f"{row['positives']}/{row['total']}",
                        ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(pairs)), [f"{names[s]} → {names[t]}" for s, t in pairs])
        ax.set(title=f"{index}. {title}", ylabel="Flagged realizations out of 10",
               xlabel="Selected directed pair", ylim=(0, 11.5))
        ax.set_yticks((0, 2, 4, 6, 8, 10))
        ax.set_xlim(-.6, len(pairs) - .4)
        ax.grid(axis="y", color="0.9", linewidth=.6)
        ax.set_axisbelow(True)
        legend_handles = ax.get_legend_handles_labels()
    fig.suptitle("All eight original toy scenarios: matched NG and NG-free comparisons\nSame evaluation windows and fitted Method-3 target draws; p ≤ .05",
                 fontsize=16)
    first_ax.legend(*legend_handles, loc="upper left", fontsize=9)
    f1_table(fig.add_subplot(grid[4, :]))
    fig.supxlabel("Source: latest frozen validation; 1,351 samples per window, n=10 per scenario, 39 target draws per pair.\nSelected-pair flags are not complete-network accuracy or BH decisions. More flags on connected/mixed raw fixtures are not automatically better:\ntheir generating graphs need not remain the conditional graphs after Hilbert-envelope extraction. No method changes or new simulations.", fontsize=10)
    save(fig, "04_original_eight_scenarios")
    (OUT / "04_original_eight_scenarios.json").write_text(json.dumps(plotted, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    flow()
    significance()
    results()
    original_toy_results()
    print(f"Saved four PNG/SVG figure pairs and the eight-scenario plot data to {OUT}")
