"""Render the completed fixed-history / signed-null diagnostic summary."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from injection.run_history_calibration import clopper_pearson

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/stage_e_transfer_entropy/simulated/network_v2/history_calibration"
NAMES = ["scalar_bivariate", "embedded_bivariate", "scalar_conditional", "embedded_conditional"]
LABELS = ["3D\nscalar pair", "5D\nembedded pair", "6D\nscalar conditional", "11D\nembedded conditional"]


def history_figure(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for n, color in ((1351, "#333333"), (5000, "#27628c")):
        values = [next(r for r in summary if r["case"] == "gaussian_edge" and r["samples"] == n
                       and r["history"] == name + "_gap1") for name in NAMES]
        axes[0, 0].plot(range(4), [r["median_ksg"] for r in values], "o-", color=color, label=f"{n} samples")
        hbo = [next(r for r in summary if r["case"] == "hbo" and r["samples"] == n
                    and r["strength"] == 16 and r["history"] == name + "_gap1") for name in NAMES]
        axes[0, 1].plot(range(4), [r["median_delta"] for r in hbo], "o-", color=color, label=f"{n} samples")
    axes[0, 0].axhline(.5 * np.log1p((.8 / .5) ** 2), color="gray", ls="--", label="Known CMI")
    axes[0, 0].set_title("Signed Gaussian control: median estimated CMI")
    axes[0, 0].set_ylabel("CMI (nats)")
    axes[0, 1].set_title("Signed HbO: median change at strongest injection")
    axes[0, 1].set_ylabel("Paired CMI change from strength 0 (nats)")
    for ax in axes[0]:
        ax.set_xticks(range(4), LABELS, fontsize=8)
        ax.set_xlabel("History / joint estimator dimension")
        ax.legend(fontsize=8)
    for n, color in ((1351, "#333333"), (5000, "#27628c")):
        for strength, marker in ((0, "o"), (16, "s")):
            rr = [next(r for r in summary if r["case"] == "hbo" and r["samples"] == n
                       and r["strength"] == strength and r["history"] == f"embedded_conditional_gap{gap}") for gap in (1, 25)]
            label = f"{n} samples, strength {strength}"
            axes[1, 0].plot([.04, 1], [r["median_own_r2"] for r in rr], marker + ("-" if strength == 0 else "--"), color=color, label=label)
            axes[1, 1].plot([.04, 1], [r["median_source_log_mse_gain"] for r in rr], marker + ("-" if strength == 0 else "--"), color=color, label=label)
    axes[1, 0].set_title("Target-only held-out predictability")
    axes[1, 0].set_ylabel("Median held-out R² (can be negative)")
    axes[1, 1].set_title("Adding source to target + other-region histories")
    axes[1, 1].set_ylabel("Median held-out log MSE-ratio gain")
    for ax in axes[1]:
        ax.set_xticks([.04, 1], ["0.04", "1.00"])
        ax.set_xlabel("Gap to latest target / other-region history (seconds)")
        ax.legend(fontsize=7)
    fig.suptitle("History diagnostics: paired synthetic controls; fixed rows and temporal exclusion")
    fig.tight_layout()
    fig.savefig(OUT / "cross_method_te_panel_history_dimension.png", dpi=150)
    plt.close(fig)


def calibration_figure(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, case in zip(axes[:2], ("independent_ar", "shared_driver_ar")):
        for method, color, offset in (("oracle", "#333333", -.12), ("fitted", "#27628c", .12)):
            rr = [next(r for r in summary if r["case"] == case and r["coupling"] == 0
                       and r["history"] == name + "_gap1" and r["null_method"] == method)
                  for name in ("scalar_conditional", "embedded_conditional")]
            y = np.array([r["rejection_rate"] for r in rr])
            errors = [y - np.array([r["ci95_low"] for r in rr]), np.array([r["ci95_high"] for r in rr]) - y]
            ax.errorbar(np.arange(2) + offset, y, yerr=errors, fmt="o", color=color, capsize=3, label=method)
        ax.axhline(.05, color="gray", ls="--", label="Nominal 5%")
        ax.set_xticks([0, 1], ["6D", "11D"])
        ax.set_xlabel("Joint estimator dimension")
        ax.set_ylabel("False-alarm fraction (95% exact CI)")
        ax.set_title("Independent AR null" if case == "independent_ar" else "Observed shared-driver AR null")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    for method, color in (("oracle", "#333333"), ("fitted", "#27628c")):
        for name, style in (("scalar_conditional", "o-"), ("embedded_conditional", "s--")):
            rr = sorted([r for r in summary if r["case"] == "shared_driver_ar" and r["coupling"] > 0
                         and r["history"] == name + "_gap1" and r["null_method"] == method], key=lambda r: r["coupling"])
            # Show operational yield, including unavailable tests in the denominator.
            # A fitted null failed in 8/20 strong-coupling replicates; 12/12 among
            # available tests must not be plotted as 100% overall detection.
            y = np.array([r["rejections"] / r["n_total"] for r in rr])
            limits = [clopper_pearson(r["rejections"], r["n_total"]) for r in rr]
            err = [y - np.array([v[0] for v in limits]), np.array([v[1] for v in limits]) - y]
            axes[2].errorbar([r["coupling"] for r in rr], y, yerr=err, fmt=style, color=color, capsize=3,
                             label=f"{method}, {'6D' if name.startswith('scalar') else '11D'}")
    axes[2].set_title("Shared-driver AR: operational detection")
    axes[2].set_xlabel("Direct source coefficient")
    axes[2].set_ylabel("Detected / all replicates (95% exact CI)")
    axes[2].set_ylim(-.02, 1.02)
    axes[2].legend(fontsize=7)
    fig.suptitle("Signed AR calibration: 1351 samples, 39 null draws; 100 null / 20 positive replicates")
    fig.tight_layout()
    fig.savefig(OUT / "cross_method_te_panel_signed_null_calibration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads((OUT / "summary.json").read_text())
    history_figure(data["history"])
    calibration_figure(data["calibration"])
    print("Saved history and signed-null calibration figures")
