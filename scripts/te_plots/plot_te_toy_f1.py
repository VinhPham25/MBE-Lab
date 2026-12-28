"""TP/TN/FP/FN + precision/recall/F1 for the eight original toy scenarios.

Reads archived records only (no simulation, no re-estimation). Same selection
as 04_original_eight_scenarios: n=1351, method3_fitted null, p <= .05.
Ground truth = `raw_graph_edge` (planted raw-signal edge) per selected pair.
Unit of classification = one (realization, selected directed pair).
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "data/simulated/te_continuous_joint_validation/records.jsonl"
CP_RECORDS = ROOT / "data/simulated/te_cp_validation/records.jsonl"  # written by validate_cp_toy.py
OUT = ROOT / "docs/figures/te_pipeline_comparison"
STEM = "07_toy_f1_confusion"
CP_STEM = "08_toy_f1_cp_comparison"
ALPHA, N_SAMPLES, N_PER_CASE = .05, 1351, 10

CASES = ("independent_white", "independent_ar", "independent_slow_ar", "one_edge",
         "common_driver", "chain", "nonlinear_one_edge", "pca_common_driver")
LABELS = {"independent_white": "1 Indep. white", "independent_ar": "2 Indep. AR",
          "independent_slow_ar": "3 Indep. slow AR", "one_edge": "4 One edge",
          "common_driver": "5 Common driver", "chain": "6 Chain",
          "nonlinear_one_edge": "7 Quadratic edge", "pca_common_driver": "8 Mixed driver"}
CHALLENGE = "pca_common_driver"  # no raw edge, but conditioners cannot fully remove G
METHODS = (("method3", "NG: Method 3", "0.45"), ("full", "NG-free: full (scalar target)", "#17659c"))
# Extra NG-free arms: PCA controls come from the FROZEN records; CP arms from validate_cp_toy.py records.
EXTRA_METHODS = (("pca2", "NG-free: PCA2 (control)", "#8aa9c1"), ("pca3", "NG-free: PCA3 (control)", "#5f8aa8"),
                 ("cp2", "NG-free: CP R=2", "#c4571a"), ("cp3", "NG-free: CP R=3", "#e38b4a"))
CP_ARMS = {"cp2": "ng_free_cp2", "cp3": "ng_free_cp3"}


def load_cp():
    """(case, seed, source, target) -> CP-record pair; empty if the CP toy run has not been done."""
    pairs = {}
    if CP_RECORDS.exists():
        for line in CP_RECORDS.open():
            rec = json.loads(line)
            for pair in rec["pairs"]:
                pairs[(rec["case"], rec["seed"], pair["source"], pair["target"])] = pair
    return pairs


def available_methods():
    """The two frozen methods, plus the extra arms when CP records exist."""
    return METHODS + (EXTRA_METHODS if CP_RECORDS.exists() else ())


def p_value(pair, method, cp=None):
    if method == "method3":
        node = pair["method3"]["method3_fitted"]
    elif method == "full":
        node = pair["continuous"]["full"]["scalar_future"]["nulls"]["method3_fitted"]
    elif method in ("pca2", "pca3"):
        node = pair["continuous"][method]["scalar_future"].get("nulls", {}).get("method3_fitted", {})
    else:  # CP arms: matched record from the CP toy run (same case/seed/pair)
        node = (cp or {}).get("arms", {}).get(CP_ARMS[method], {}).get("method3_fitted", {})
    if not node.get("available") or not np.isfinite(node.get("p_value", np.nan)):
        return None
    return node["p_value"]


def load(methods=METHODS):
    rows = []  # one per (method, case, seed, pair)
    cp = load_cp() if any(m[0] in CP_ARMS for m in methods) else {}
    for line in RECORDS.open():
        rec = json.loads(line)
        if rec["case"] not in CASES or rec["n_samples"] != N_SAMPLES:
            continue
        for pair in rec["pairs"]:
            if pair["history_mode"] != "learned":
                continue
            for method, _, _ in methods:
                p = p_value(pair, method, cp.get((rec["case"], rec["seed"], pair["source"], pair["target"])))
                rows.append(dict(method=method, case=rec["case"], seed=rec["seed"],
                                 source=pair["source"], target=pair["target"],
                                 truth=bool(pair["raw_graph_edge"]),
                                 p_value=p, flagged=None if p is None else p <= ALPHA))
    return rows


def confusion(rows):
    valid = [r for r in rows if r["flagged"] is not None]
    c = dict(TP=sum(r["truth"] and r["flagged"] for r in valid),
             FN=sum(r["truth"] and not r["flagged"] for r in valid),
             FP=sum(not r["truth"] and r["flagged"] for r in valid),
             TN=sum(not r["truth"] and not r["flagged"] for r in valid),
             missing=len(rows) - len(valid))
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    c["precision"] = tp / (tp + fp) if tp + fp else None
    c["recall"] = tp / (tp + fn) if tp + fn else None
    c["specificity"] = tn / (tn + fp) if tn + fp else None
    c["F1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    c["accuracy"] = (tp + tn) / len(valid) if valid else None
    return c


def bootstrap_f1(rows, n=2000, seed=0):
    """Resample realizations (seed ids) within each case; keeps pair clustering."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["seed"]), []).append(r)
    keys_by_case = {}
    for case, s in by:
        keys_by_case.setdefault(case, []).append((case, s))
    vals = []
    for _ in range(n):
        sample = []
        for case, keys in keys_by_case.items():
            for i in rng.integers(0, len(keys), len(keys)):
                sample += by[keys[i]]
        f = confusion(sample)["F1"]
        if f is not None:
            vals.append(f)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    rows = load()
    result = {"alpha": ALPHA, "n_samples": N_SAMPLES, "truth": "raw_graph_edge",
              "unit": "(realization, selected directed pair)", "methods": {}}
    for method, name, _ in METHODS:
        mrows = [r for r in rows if r["method"] == method]
        nochal = [r for r in mrows if r["case"] != CHALLENGE]
        per_case = {c: confusion([r for r in mrows if r["case"] == c]) for c in CASES}
        result["methods"][method] = {
            "name": name, "all_8": confusion(mrows), "excl_8": confusion(nochal),
            "all_8_F1_boot95": bootstrap_f1(mrows), "excl_8_F1_boot95": bootstrap_f1(nochal),
            "per_case": per_case}
        assert sum(per_case[c]["TP"] + per_case[c]["FN"] + per_case[c]["FP"] + per_case[c]["TN"]
                   + per_case[c]["missing"] for c in CASES) == len(mrows)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{STEM}.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / f"{STEM}_per_scenario.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "scenario", "TP", "FP", "FN", "TN", "missing"])
        for method, _, _ in METHODS:
            for c in CASES:
                d = result["methods"][method]["per_case"][c]
                w.writerow([method, c, d["TP"], d["FP"], d["FN"], d["TN"], d["missing"]])

    # ---- figure ----
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.05))
    for j, (method, name, color) in enumerate(METHODS):
        ax = fig.add_subplot(grid[0, j])
        d = result["methods"][method]["all_8"]
        mat = np.array([[d["TP"], d["FN"]], [d["FP"], d["TN"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(mat.max(), 1))
        for (i, k), v in np.ndenumerate(mat):
            lab = (("TP", "FN"), ("FP", "TN"))[i][k]
            ax.text(k, i, f"{lab}\n{v}", ha="center", va="center", fontsize=16,
                    color="white" if v > mat.max() * .55 else "#172b3a", weight="bold")
        ax.set_xticks((0, 1), ("Flagged", "Not flagged"))
        ax.set_yticks((0, 1), ("Planted edge", "No planted edge"))
        ax.set_title(f"{name}\nF1 = {d['F1']:.2f}  P = {d['precision']:.2f}  R = {d['recall']:.2f}",
                     fontsize=12)
    # metrics bars
    ax = fig.add_subplot(grid[0, 2])
    metrics = ("precision", "recall", "specificity", "F1")
    x = np.arange(len(metrics))
    for off, (method, name, color) in zip((-.2, .2), METHODS):
        vals = [result["methods"][method]["all_8"][m] for m in metrics]
        ax.bar(x + off, vals, .38, color=color, label=name)
        for xx, v in zip(x + off, vals):
            ax.text(xx, v + .015, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, metrics)
    ax.set(ylim=(0, 1.12), title="Pooled metrics, all 8 scenarios")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)

    # per-scenario stacked outcomes
    ax = fig.add_subplot(grid[1, :2])
    comps = (("TP", "#2a8c4a"), ("TN", "#9ecae1"), ("FP", "#d1495b"), ("FN", "#f2a541"))
    width = .38
    xs = np.arange(len(CASES))
    for off, (method, name, color) in zip((-.2, .2), METHODS):
        bottom = np.zeros(len(CASES))
        for comp, ccol in comps:
            vals = np.array([result["methods"][method]["per_case"][c][comp] for c in CASES], float)
            ax.bar(xs + off, vals, width, bottom=bottom, color=ccol, edgecolor="white", linewidth=.6,
                   label=comp if method == "method3" else None, alpha=1 if method == "full" else .55)
            for xx, b, v in zip(xs + off, bottom, vals):
                if v:
                    ax.text(xx, b + v / 2, int(v), ha="center", va="center", fontsize=8)
            bottom += vals
        for xx in xs + off:
            ax.text(xx, -1.6, "NG" if method == "method3" else "free", ha="center", fontsize=7, color="0.35")
    ax.set_xticks(xs, [LABELS[c] for c in CASES], fontsize=9)
    ax.tick_params(axis="x", pad=18)
    ax.set(ylabel="(realization × pair) count", ylim=(0, 31),
           title="Outcome per scenario (left bar faded = NG Method 3, right bar solid = NG-free)")
    ax.legend(ncol=4, fontsize=9, loc="upper left")

    # F1 with and without scenario 8
    ax = fig.add_subplot(grid[1, 2])
    for off, (method, name, color) in zip((-.2, .2), METHODS):
        for i, key in enumerate(("all_8", "excl_8")):
            d = result["methods"][method]
            v = d[key]["F1"]
            lo, hi = d[f"{key}_F1_boot95"]
            ax.bar(i + off, v, .38, color=color, label=name if i == 0 else None)
            ax.errorbar(i + off, v, yerr=[[v - lo], [hi - v]], color="k", capsize=4, linewidth=1)
            ax.text(i + off, hi + .02, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks((0, 1), ("All 8", "Excl. 8\n(mixed driver)"))
    ax.set(ylim=(0, 1.15), ylabel="F1", title="F1 with 95% bootstrap CI")
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)

    fig.suptitle("Toy dataset: detection accuracy (TP/FP/FN/TN, F1) for the eight original scenarios\n"
                 f"{N_SAMPLES} samples/window, n={N_PER_CASE} realizations/scenario, p ≤ {ALPHA}, "
                 "positive = planted raw-signal edge", fontsize=15)
    fig.supxlabel("Pooled over 13 selected directed pairs × 10 realizations = 130 decisions (60 true edges, 70 non-edges). "
                  "Indirect pairs (chain X→Z1, common-driver Y→Z1) count as non-edges.\n"
                  "Scenario 8 has no raw edge but conditioners only weakly remove the shared driver, so its 'false positives' are partly "
                  "expected; F1 is shown with and without it. Bootstrap resamples realizations within scenario.\n"
                  "Selected pairs only (not full-network accuracy); counts are small, so differences of a few decisions are not significant.",
                  fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=160)
    plt.close(fig)

    for method, name, _ in METHODS:
        for key in ("all_8", "excl_8"):
            d = result["methods"][method][key]
            print(f"{name:32s} {key:6s} TP={d['TP']} FP={d['FP']} FN={d['FN']} TN={d['TN']} "
                  f"miss={d['missing']} P={d['precision']:.3f} R={d['recall']:.3f} F1={d['F1']:.3f} "
                  f"CI={result['methods'][method][key + '_F1_boot95']}")


def main_cp_comparison():
    """All arms (frozen two + PCA controls + CP) on the same decisions; separate stem, frozen 07 untouched."""
    methods = available_methods()
    if len(methods) == len(METHODS):
        print("No CP toy records; skipping", CP_STEM)
        return
    rows = load(methods)
    result = {"alpha": ALPHA, "n_samples": N_SAMPLES, "truth": "raw_graph_edge", "methods": {}}
    for method, name, _ in methods:
        mrows = [r for r in rows if r["method"] == method]
        nochal = [r for r in mrows if r["case"] != CHALLENGE]
        result["methods"][method] = {
            "name": name, "all_8": confusion(mrows), "excl_8": confusion(nochal),
            "all_8_F1_boot95": bootstrap_f1(mrows), "excl_8_F1_boot95": bootstrap_f1(nochal),
            "per_case": {c: confusion([r for r in mrows if r["case"] == c]) for c in CASES}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{CP_STEM}.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / f"{CP_STEM}_per_scenario.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "scenario", "TP", "FP", "FN", "TN", "missing"])
        for method, _, _ in methods:
            for c in CASES:
                d = result["methods"][method]["per_case"][c]
                w.writerow([method, c, d["TP"], d["FP"], d["FN"], d["TN"], d["missing"]])
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": (1, 1.5)})
    ax = axes[0]
    x = np.arange(2)
    width = .8 / len(methods)
    for j, (method, name, color) in enumerate(methods):
        d = result["methods"][method]
        v = [d["all_8"]["F1"], d["excl_8"]["F1"]]
        ci = [d["all_8_F1_boot95"], d["excl_8_F1_boot95"]]
        pos = x - .4 + width * (j + .5)
        ax.bar(pos, v, width * .92, color=color, label=name)
        ax.errorbar(pos, v, yerr=[[a - c[0] for a, c in zip(v, ci)], [c[1] - a for a, c in zip(v, ci)]],
                    color="k", capsize=3, linewidth=1, linestyle="none")
        for xx, a in zip(pos, v):
            ax.text(xx, a + .035, f"{a:.2f}", ha="center", fontsize=8, rotation=90)
    ax.set_xticks(x, ("All 8", "Excl. 8\n(mixed driver)"))
    ax.set(ylim=(0, 1.2), ylabel="F1", title="F1 with 95% bootstrap CI")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", color="0.9"); ax.set_axisbelow(True)
    ax = axes[1]
    fp = np.array([[result["methods"][m]["per_case"][c]["FP"] for c in CASES] for m, _, _ in methods])
    fn = np.array([[result["methods"][m]["per_case"][c]["FN"] for c in CASES] for m, _, _ in methods])
    cells = np.array([[f"FP {a} / FN {b}" for a, b in zip(r1, r2)] for r1, r2 in zip(fp, fn)])
    ax.imshow(fp, cmap="Reds", vmin=0, vmax=max(fp.max(), 1))
    for (i, k), text in np.ndenumerate(cells):
        ax.text(k, i, text, ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(CASES)), [LABELS[c].replace(" ", "\n", 1) for c in CASES], fontsize=8)
    ax.set_yticks(range(len(methods)), [m[1] for m in methods], fontsize=9)
    ax.set_title("False positives (shading) and false negatives per scenario")
    fig.suptitle("Toy benchmark: CP-compressed conditioners vs NG, NG-free full and PCA controls\n"
                 f"{N_SAMPLES} samples/window, 10 realizations/scenario, same fitted Method-3 draws, p ≤ {ALPHA}",
                 fontsize=14)
    fig.supxlabel("Same 130 decisions for every method (selected pairs only). PCA2/PCA3 are from the frozen validation; "
                  "CP from validate_cp_toy.py, whose replication gate reproduced the frozen NG-free values exactly.\n"
                  "Counts are small: differences of a few decisions are not significant. Scenario 8 has no raw edge but a weakly removed shared driver.",
                  fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{CP_STEM}.{ext}", dpi=160)
    plt.close(fig)
    for method, name, _ in methods:
        for key in ("all_8", "excl_8"):
            d = result["methods"][method][key]
            print(f"{name:32s} {key:6s} TP={d['TP']} FP={d['FP']} FN={d['FN']} TN={d['TN']} miss={d['missing']} "
                  f"F1={d['F1']:.3f} CI={result['methods'][method][key + '_F1_boot95']}")


if __name__ == "__main__":
    main()
    main_cp_comparison()
