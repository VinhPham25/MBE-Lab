"""Overview diagram of the four conditioner-handling arms: NG (Method 3), NG-free, PCA, CP.

Draws a static schematic from the arm definitions in scripts/cp_conditioner/ksg_arms.py and the
pair-input shapes in scripts/continuous_joint_te.py. It does not estimate anything or read results.
Run from scripts/:  ../.venv/bin/python te_plots/plot_te_pipeline_arms.py
"""
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from te_plots.plot_te_pipeline_comparison import INK, BORDER, LIGHT, BLUE, OUT, diagram, arrow, save  # noqa: E402

CP_FILL = "#fdebd0"


def cell(ax, x, y, w, h, title, body, fill, width):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.006,rounding_size=.012",
                                facecolor=fill, edgecolor=BORDER, linewidth=1))
    ax.text(x + w / 2, y + h - .028, title, ha="center", va="top", fontsize=11.5, weight="bold", color=INK)
    wrapped = "\n".join(textwrap.fill(line, width) for line in body.split("\n"))
    ax.text(x + w / 2, y + (h - .05) / 2, wrapped, ha="center", va="center", fontsize=10, linespacing=1.35, color=INK)


def arms_overview():
    fig, ax = diagram("The four arms: how each one handles the conditioner", size=(16, 11.5))
    fig.text(.035, .905, "Same data, same pair, same null draws. Only the treatment of the other three regions' history differs.",
             fontsize=11, color=BORDER)

    cell(ax, .01, .835, .30, .155, "1. Five ROI envelopes",
         "Hilbert amplitude of HbO, normalized.\n1,351 samples per 54 s window", LIGHT, 40)
    cell(ax, .37, .835, .62, .155, "2. Histories for one pair (source to target)",
         "Source: 2 embedding coordinates. Target now: 1. Target past: 2.\n"
         "Conditioner: the other 3 ROIs, 2 embedding coordinates each, at lags taken from that ROI's selected lag.",
         LIGHT, 80)
    arrow(ax, (.315, .91), (.365, .91))

    cols = [(.01, "NG (Method 3)", LIGHT), (.265, "NG-free", BLUE),
            (.52, "PCA2 / PCA3 (control)", BLUE), (.775, "CP rank 2 / 3", CP_FILL)]
    w = .215
    for x, name, _ in cols:
        ax.text(x + w / 2, .775, name, ha="center", fontsize=14, weight="bold", color=INK)
        arrow(ax, (.68, .83), (x + w / 2, .795))

    compress = [
        ("3. Symbols", "Source, target state, own past: Neural Gas labels.\nConditioner: 6 values (3 ROIs x 2) "
         "to 2 PCA scores to 2 binned labels.", LIGHT),
        ("3. Keep all 6", "Conditioner: the same 6 values, rotated and scaled by PCA (fit on the training window). "
         "No direction dropped.", BLUE),
        ("3. Keep top 2 or 3", "Same 6 values, PCA (training window), keep the top 2 (PCA2) or 3 (PCA3) directions.", BLUE),
        ("3. CP decomposition", "Conditioner tensor: 3 ROIs x 2 embed x 3 lags (18 values per sample). "
         "ALS fits ROI, embed and lag factors on the training window; frozen factors score every window. "
         "Keep R = 2 or 3 scores.", CP_FILL),
    ]
    for (x, _, _), (title, body, fill) in zip(cols, compress):
        cell(ax, x, .50, w, .25, title, body, fill, 31)
        arrow(ax, (x + w / 2, .495), (x + w / 2, .455))

    inputs = [
        ("4. One row = 5 category IDs", "[source, target, target past,\nPC1 bin, PC2 bin]", LIGHT),
        ("4. One row = 11 numbers", "source 2 + target now 1 +\ntarget past 2 + conditioner 6", BLUE),
        ("4. One row = 7 or 8 numbers", "source 2 + target now 1 +\ntarget past 2 + conditioner 2 or 3", BLUE),
        ("4. One row = 7 or 8 numbers", "source 2 + target now 1 +\ntarget past 2 + CP scores 2 or 3", CP_FILL),
    ]
    for (x, _, _), (title, body, fill) in zip(cols, inputs):
        cell(ax, x, .30, w, .15, title, body, fill, 31)
    for x, _, _ in cols:
        arrow(ax, (x + w / 2, .295), (x + w / 2, .265))

    cell(ax, .01, .14, w, .12, "5. Symbolic TE", "Count recurring label combinations;\naverage log conditional-frequency ratios",
         LIGHT, 31)
    cell(ax, .265, .14, .725, .12, "5. KSG conditional mutual information (continuous)",
         "Distance to the 4th nearest neighbour in the full space; count neighbours inside the same box in each subspace. "
         "Identical estimator, Theiler window and settings for NG-free, PCA and CP.", BLUE, 112)
    arrow(ax, (.5, .135), (.5, .115))
    arrow(ax, (.1175, .135), (.1175, .115))

    cell(ax, .01, .01, .98, .10, "6. Same significance test for every arm",
         "39 fitted-null target draws shared by all arms, same per-pair seeds. Observed TE vs null: p-value and "
         "ETE = observed minus mean of the 39 null draws. Flag if p <= 0.05. Unavailable estimates stay NaN with a reason.",
         LIGHT, 150)
    fig.text(.035, .035,
             "PCA, scaling and CP factors are fit on a separate training window only. Production conditional_te_v3 is untouched; "
             "NG-free, PCA and CP are research arms (scripts/cp_conditioner/ksg_arms.py).\n"
             "NG-free keeps 6 conditioner directions from one lag per ROI; CP sees 18 values (3 lags per ROI) and compresses them to R.",
             fontsize=9.5, color=INK, linespacing=1.5)
    save(fig, "10_pipeline_arms_overview")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    arms_overview()
    print(f"Saved {OUT / '10_pipeline_arms_overview.png'} and .svg")
