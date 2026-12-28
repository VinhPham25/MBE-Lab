"""Export explanatory pipeline diagrams for the advisor-meeting report.

This reads no recordings and runs no TE estimation or new validation.
"""
from pathlib import Path
import argparse
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = [
    dict(stem="01_original_ng", title="Starting point: original NG pipeline before the first repairs",
         status="Historical reference — known implementation defects", training="ROI signals\nSame window used for fitting and testing",
         history="Embedded histories\nOne tested lag also shifts conditioner histories",
         source="Source + target\nNG prototype symbols",
         context="Other ROI histories\nPCA scores assigned using incompatible NG coordinates",
         statistic="Joint symbolic TE\nTake maximum across 300 tested lags",
         null="Shift source\nSource–conditioner relationship is disrupted",
         repeat="Surrogate TE\nEvaluate only the observed winning lag",
         decision="Observed maximum vs fixed-lag null\nUnequal search makes significance too optimistic",
         changed=("context", "repeat", "decision"),
         note="Problem: the observed statistic wins a lag search that its reference distribution does not repeat. PCA symbol assignment also uses the wrong coordinate system."),
    dict(stem="02_first_repairs", title="Version 1: immediate implementation repairs",
         status="Implementation repaired; source-shift null remains approximate", training="ROI signals\nSame-window analysis remains",
         history="Embedded histories\nCommon target rows across tested lags; shared lag timing remains",
         source="Source + target\nNG prototype symbols retained",
         context="Other ROI histories\nPCA scores binned in their own space; every retained PC is a context axis",
         statistic="Joint symbolic TE\nObserved maximum across all tested lags",
         null="Restricted source shifts\nExclude near-zero and searched-lag shifts",
         repeat="Repeat full lag search\nEvery surrogate gets the same maximum statistic",
         decision="Matched maximum vs maximum\nPlus-one p-value; unsupported results stay unavailable",
         changed=("context", "repeat", "decision"),
         note="Also fixed missing edges stored as zero, sparse-table handling, and stale-cache reuse. These repairs made poor nonlinear recovery visible instead of calling almost every edge significant."),
    dict(stem="03_independent_histories", title="Version 2: independent histories and conditional target bootstrap",
         status="Current production baseline: conditional_te_v3", training="Evaluation + separate training window\nFit histories and representations on training only",
         history="ROI-specific histories\nEach source and conditioner gets its own lag relative to target",
         source="Source + target\nTraining-fitted NG symbols; three-symbol alphabet",
         context="Joint conditioner histories\nTwo training-fitted PCs; each independently binned to three symbols",
         statistic="Joint symbolic TE\nTest the training-selected source lag",
         null="Simulate target under source exclusion\nLinear reduced log-envelope AR + conditioner terms + residual blocks",
         repeat="Rebuild target histories\nSource and all conditioner trajectories stay fixed",
         decision="Observed vs target-null TE\nBH across network edges; explicit availability",
         changed=("training", "history", "null", "repeat"),
         note="Why: independent timing reduces indirect-chain artifacts; simulating the target preserves observed source–conditioner dependence that source shifts could destroy. The fitted target law still requires validation."),
    dict(stem="04_diagnostic_phase", title="Diagnostic phase: inspect the repaired NG pipeline before changing it",
         status="Research probes — the production pipeline stays at Version 2", training="Independent train/test fixtures\nAdd controls starting directly at positive envelopes",
         history="Crossed history probes\nLearned lags vs specified reference source and conditioner lags",
         source="Same NG statistic\nAlso inspect continuous information at matched histories",
         context="Representation probes\nFull envelope histories → PCA scores → categorical bins",
         statistic="Compare controlled assays\nSeparate timing, information loss, and weak post-transform effects",
         null="Inspect the fitted target law\nCheck residual autocorrelation and variance clustering",
         repeat="Known-law controls\nDoes inference improve when target draws come from the true synthetic law?",
         decision="Diagnosis, not promotion\nIdentify mechanisms worth changing; retain unfavorable controls",
         changed=("history", "context", "null", "decision"),
         note="Finding: successful linear cases did not prove nonlinear readiness. Some confounder information survived in full envelopes but was lost after PCA, while the fitted null also missed relevant structure."),
    dict(stem="05_combined_candidate", title="Version 3: combined predictive-conditioner and adaptive-null candidate",
         status="Research candidate — rejected for production", training="Independent train/test fixtures\nFit nonlinear predictor coordinates on training",
         history="Same history framework\nOrdinary fixtures use learned lags; native reference assays are labeled",
         source="Source + target\nNG symbols retained",
         context="New conditioner summaries\nJoint quadratic predictions of target mean and variance, then symbols",
         statistic="Joint symbolic TE\nStill uses a categorical count table",
         null="Expanded target simulation\nNonlinear mean + external variance + ARCH feedback + longer blocks",
         repeat="Rebuild target histories\nReject unstable or nonfinite simulations explicitly",
         decision="Paired fresh evaluation\nTwo missing inferences and linear-case regressions → reject",
         changed=("context", "null", "decision"),
         note="The bundle improved one nonlinear-common-cause test, but changed too much at once. Unstable variance recursion and worse linear graph recovery prevented adoption."),
    dict(stem="06_method3_mean_only", title="Version 4: method 3 — isolate the nonlinear target mean",
         status="Stable research comparator — production remains conditional_te_v3", training="Independent train/test fixtures\nTraining defines nonlinear feature coordinates",
         history="Baseline histories retained\nDo not retune the source or conditioner timing",
         source="Source + target\nUnchanged NG symbols",
         context="Unchanged conditioner representation\nTwo PCA axes with three symbols each",
         statistic="Unchanged joint symbolic TE\nThis isolates the null-model change",
         null="Add only a nonlinear conditioner mean\nKeep baseline AR dynamics and cube-root residual blocks; no ARCH recursion",
         repeat="Rebuild target histories\nUse a joint Z-only mean correction without a direct source term",
         decision="Large frozen paired evaluation\nNonlinear-mean confounding improves; variance confounding remains",
         changed=("null", "decision"),
         note="Key distinction: method 3 improves what simulated target paths look like under the null. It does not remove NG or replace the joint TE statistic."),
    dict(stem="07_continuous_pilot", title="Version 5: NG-free joint continuous estimator — pilot",
         status="Research pilot — five realizations per scenario", training="Independent train/test fixtures\nContinuous preparation never fits NG",
         history="Same selected histories\nRemove target coordinates already contained in own-past context",
         source="Continuous source + target histories\nTraining scaling; embedded target is the primary endpoint",
         context="One joint continuous context\nOwn past + full conditioner histories, or PCA2/PCA3 scores",
         statistic="Nearest-neighbor joint CMI\nk=4; exclude temporal neighbors consistently in every count space",
         null="Shared target paths\nMethod-3 fitted draws and known target-law draws on native controls",
         repeat="Rebuild both target histories\nNo NG bins or discrete contingency table in continuous branch",
         decision="39-draw selected-pair tests\nKeep method 3 as comparator; scalar future is point-estimate diagnostic only",
         changed=("source", "context", "statistic", "decision"),
         note="This implements the NG-free direction while keeping every conditioner in one joint probability problem. Separately conditioned TE values are not summed or averaged."),
    dict(stem="08_continuous_validation", title="Version 6: frozen NG-free validation — latest completed study",
         status="Research candidate — encouraging power, unresolved calibration and bias", training="Independent train/test fixtures\n270 windows, 320 selected pairs; frozen before fresh sampling",
         history="Same fixed history design\nPaired target endpoints share rows, contexts, and target draws",
         source="Primary: scalar target future\nEmbedded-target CMI retained with complete inference as an ablation",
         context="Primary: full joint context\nPCA2/PCA3 retained as information-loss comparisons",
         statistic="Joint continuous CMI\nAbout 1,050 rows / 11–12 joint dimensions at the available length",
         null="Keep null procedures separate\nKnown-law reference vs fitted-method-3 diagnostic; no new real-data null",
         repeat="Full surrogate inference for both endpoints\nAdd 675 / 1,351 / 2,702-sample and Gaussian-bias checks",
         decision="Record power, false positives, bias, availability\n20/20 nonlinear edges, but 3/20 linear-null rejections and substantial bias",
         changed=("source", "context", "repeat", "decision"),
         note="All 3,000 continuous inference entries are available. This is selected-pair testing, not full-network BH certification; production and earlier archives remain unchanged."),
]


def pipeline_figure(version):
    fig = plt.figure(figsize=(16, 8), facecolor="white")
    ax = fig.add_axes([.035, .08, .93, .76])
    ax.set(xlim=(-.01, 1.01), ylim=(0, 1))
    ax.axis("off")
    normal, accent, ink, border = "#f2f4f6", "#dcebf5", "#172b3a", "#687987"
    positions = {
        "training": (.0, .61, .16, .25), "envelope": (.205, .61, .135, .25),
        "history": (.385, .61, .16, .25), "source": (.59, .76, .18, .23),
        "context": (.59, .44, .18, .27), "statistic": (.815, .61, .18, .25),
        "null": (.0, .05, .31, .25), "repeat": (.37, .05, .31, .25),
        "decision": (.74, .05, .255, .25),
    }
    for key, (x, y, w, h) in positions.items():
        text = "Hilbert amplitude\nAnalyze envelope dynamics, not signed HbO" if key == "envelope" else version[key]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=.012",
                                   facecolor=accent if key in version["changed"] else normal,
                                   edgecolor=border, linewidth=1))
        lines = text.split("\n")
        width = max(16, int(w * 160))
        wrapped = "\n".join(textwrap.fill(line, width=width) for line in lines)
        ax.text(x+w/2, y+h/2, wrapped, ha="center", va="center", fontsize=10, color=ink, linespacing=1.35)
    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                    linewidth=1.2, color=border, connectionstyle="arc3"))
    arrow((.164, .735), (.20, .735))
    arrow((.345, .735), (.38, .735))
    arrow((.55, .77), (.585, .875))
    arrow((.55, .66), (.585, .575))
    arrow((.775, .875), (.81, .77))
    arrow((.775, .575), (.81, .66))
    arrow((.315, .175), (.365, .175))
    arrow((.685, .175), (.735, .175))
    arrow((.905, .60), (.905, .31))
    ax.text(.01, .37, "SIGNIFICANCE: build a reference with source influence excluded", fontsize=10, weight="bold", color=ink)
    fig.text(.035, .955, version["title"], fontsize=19, weight="bold", color=ink)
    fig.text(.035, .915, version["status"], fontsize=12, color=border)
    fig.text(.035, .878, "Blue boxes identify the main differences or issues emphasized at this stage. Native envelope controls enter after Hilbert extraction.", fontsize=10, color=border)
    fig.text(.035, .850, "The two representation boxes are parallel branches. Every joint TE/CMI calculation also conditions on the target's own past.", fontsize=10, color=border)
    fig.text(.035, .025, textwrap.fill(version["note"], 155), fontsize=10, color=ink, va="bottom", linespacing=1.4)
    return fig


def joint_figure():
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.subplots_adjust(left=.03, right=.97, top=.80, bottom=.12)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    def box(x, y, w, h, text, fill):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle="round,pad=.01",facecolor=fill,edgecolor="#687987"))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=12,linespacing=1.4)
    box(.015,.26,.22,.47,"Source X + target Y\n\nOther regions A, B, C\nOwn target past", "#f2f4f6")
    box(.34,.60,.62,.30,"Implemented: one joint context\nTE(X → Y | own past, A, B, C)","#dcebf5")
    box(.34,.08,.62,.30,"Not implemented as a substitute: separate estimates\nTE | A, TE | B, TE | C → sum / average\nThese generally measure a different quantity.","#f2f4f6")
    for y in (.75,.23):
        ax.add_patch(FancyArrowPatch((.25,.50),(.32,y),arrowstyle="-|>",mutation_scale=14,color="#687987"))
    fig.suptitle("What changed about multivariate conditioning?",fontsize=18,weight="bold")
    fig.text(.5,.025,"Two conditioners can jointly explain the target even when neither explains it alone. Removing NG does not remove this need for joint conditioning.",ha="center",fontsize=11)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"docs/figures/te_pipeline_evolution")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with PdfPages(args.output/"pipeline_versions.pdf") as pdf:
        for version in VERSIONS:
            fig=pipeline_figure(version)
            for extension in ("png","svg"):
                fig.savefig(args.output/f"{version['stem']}.{extension}",dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
        fig=joint_figure()
        for extension in ("png","svg"):
            fig.savefig(args.output/f"09_joint_conditioning.{extension}",dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
    print(f"Saved 9 diagram pairs and PDF to {args.output}")


if __name__ == "__main__":
    main()
