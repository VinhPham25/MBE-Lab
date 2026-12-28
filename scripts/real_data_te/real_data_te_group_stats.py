"""Subject-level Expert-vs-Novice stats, null coverage and flag-rate calibration for the
real-data Method 3 (NG) / NG-free runs written by run_real_data_te.py.

Unit of inference = SUBJECT (mean over that subject's valid windows), never window:
windows within a subject are not independent. n = 7 Expert vs 6 Novice (NG-free: 5
Novice because R5 has no NG-free estimate). Exploratory; no calibrated real-data null.

Outputs (in outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free/):
  group_stats_h1_expert_vs_novice.csv        Mann-Whitney per method x measure x connection, BH-FDR
  calibration_flag_rate_real_vs_shifted.csv  flag rate (p<=.05) real vs circularly-shifted control
  group_ete_panel_coverage_flag_rate.png     4-panel summary figure
Run from scripts/:  ../.venv/bin/python real_data_te/real_data_te_group_stats.py [--cp]
  --cp: NG-free vs CP2/CP3 comparison -> *_cp.csv and group_ete_panel_cp_flag_rate.png (frozen outputs untouched)
"""
from __future__ import annotations

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import mannwhitneyu

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import ALL_METHODS, ALPHA, LABELS, METHODS, OUT, ROOT

SHIFT_DIRS = sorted((OUT / "shifted_null").glob("seed_*"))
MEASURES = ("ete_connectivity", "connectivity")
COLORS = {"Expert": "#17659c", "Novice": "#c8782a"}


def subjects():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())["stage_e_transfer_entropy"]["subjects"]
    return {"Expert": list(cfg["Expert"]), "Novice": list(cfg["Novice"])}


def load(directory, subject, method):
    path = directory / f"sub-{subject}_{method}_connectivity.npz"
    return np.load(path, allow_pickle=True) if path.exists() else None


def stack(d, key):
    """(20, n_windows_total) across all trials of one subject."""
    return np.concatenate([d[f"{t}_{key}"] for t in d["trial_ids"]], axis=1)


def subject_means(directory, method, measure, groups):
    """{group: array (n_subjects, 20)} of per-subject window means (NaN if no valid window)."""
    out = {}
    for g, subs in groups.items():
        rows = []
        for s in subs:
            d = load(directory, s, method)
            if d is None:
                continue
            v = stack(d, measure)
            with np.errstate(all="ignore"):
                rows.append(np.nanmean(np.where(np.isfinite(v), v, np.nan), axis=1))
        out[g] = np.array(rows)
    return out


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    ranked = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[order] = np.minimum(ranked, 1)
    q[ok] = tmp
    return q


CP_METHODS = {m: ALL_METHODS[m] for m in ("ng_free", "ng_free_cp2", "ng_free_cp3")}  # --cp comparison set


def h1_table(groups, methods=METHODS, filename="group_stats_h1_expert_vs_novice.csv"):
    rows = []
    for method in methods:
        for measure in MEASURES:
            sm = subject_means(OUT, method, measure, groups)
            ps, block = [], []
            for i, label in enumerate(LABELS):
                e, n = sm["Expert"][:, i], sm["Novice"][:, i]
                e, n = e[np.isfinite(e)], n[np.isfinite(n)]
                if len(e) >= 3 and len(n) >= 3:
                    res = mannwhitneyu(e, n, alternative="two-sided")
                    u, p = float(res.statistic), float(res.pvalue)
                else:
                    u = p = np.nan
                ps.append(p)
                block.append(dict(method=method, measure=measure, connection=label,
                                  n_expert=len(e), n_novice=len(n),
                                  mean_expert=float(e.mean()) if len(e) else np.nan,
                                  mean_novice=float(n.mean()) if len(n) else np.nan,
                                  expert_minus_novice=float(e.mean() - n.mean()) if len(e) and len(n) else np.nan,
                                  U=u, p_value=p))
            for r, q in zip(block, bh(ps)):
                r["q_fdr_bh"] = float(q)
            rows += block
    with (OUT / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("H1 Expert vs Novice (subject-level Mann-Whitney, 20 connections per row, BH-FDR):")
    for method in methods:
        for measure in MEASURES:
            r = [x for x in rows if x["method"] == method and x["measure"] == measure]
            p = np.array([x["p_value"] for x in r])
            print(f"  {methods[method]:24s} {measure:17s} min p={np.nanmin(p):.3f}  "
                  f"p<.05 (uncorrected): {int(np.nansum(p < .05))}/20  FDR q<.05: "
                  f"{int(np.nansum(np.array([x['q_fdr_bh'] for x in r]) < .05))}/20  "
                  f"n={r[0]['n_expert']}v{max(x['n_novice'] for x in r)}")
    return rows


def flag_rates(directories, method, groups):
    """Per-subject flag rate over all pairs/windows (and shift seeds) with an available null."""
    out = {}
    for g, subs in groups.items():
        vals = []
        for s in subs:
            ds = [d for d in (load(x, s, method) for x in directories) if d is not None]
            if not ds:
                continue
            p = np.concatenate([stack(d, "p_value").ravel() for d in ds])
            ok = np.isfinite(p)
            if ok.sum():
                vals.append((s, float(np.mean(p[ok] <= ALPHA)), int(ok.sum()), int((p[ok] <= ALPHA).sum())))
        out[g] = vals
    return out


def calibration_table(groups, methods=METHODS, filename="calibration_flag_rate_real_vs_shifted.csv"):
    rows = []
    for label, directory in (("real", [OUT]), ("shifted", SHIFT_DIRS)):
        if not directory:
            continue
        for method in methods:
            fr = flag_rates(directory, method, groups)
            for g, vals in fr.items():
                if not vals:
                    continue
                rates = np.array([v[1] for v in vals])
                n, k = sum(v[2] for v in vals), sum(v[3] for v in vals)
                rows.append(dict(data=label, method=method, group=g, n_subjects=len(vals),
                                 n_tests=n, n_flagged=k, pooled_flag_rate=k / n,
                                 subject_mean_flag_rate=float(rates.mean()),
                                 subject_se=float(rates.std(ddof=1) / np.sqrt(len(rates))) if len(rates) > 1 else np.nan))
    with (OUT / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"Flag rate at p<={ALPHA} (nominal {ALPHA:.0%}); subject mean +- SE, pooled in brackets:")
    for r in rows:
        print(f"  {r['data']:8s} {methods[r['method']]:24s} {r['group']:7s} {r['subject_mean_flag_rate']:.3f} "
              f"+- {r['subject_se']:.3f}  [{r['n_flagged']}/{r['n_tests']}={r['pooled_flag_rate']:.3f}]")
    return rows


def figure(groups, calib):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    x = np.arange(20)
    for ax, method in zip(axes[0], METHODS):
        sm = subject_means(OUT, method, "ete_connectivity", groups)
        for off, g in zip((-.2, .2), ("Expert", "Novice")):
            m = np.nanmean(sm[g], axis=0)
            se = np.nanstd(sm[g], axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(sm[g]), axis=0))
            ax.bar(x + off, m, .4, yerr=se, color=COLORS[g], capsize=2, label=f"{g} (n={len(sm[g])})")
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(x, LABELS, rotation=70, ha="right", fontsize=8)
        ax.set(ylabel="Effective TE = observed - null mean (nats)",
               title=f"{METHODS[method]}: subject-mean ETE per connection (±SE)")
        ax.legend(fontsize=8)
    ax = axes[1][0]
    import csv as _csv
    cov = list(_csv.DictReader((OUT / "coverage_by_subject.csv").open()))
    names = [c["subject"] for c in cov]
    xx = np.arange(len(cov))
    ax.bar(xx - .2, [float(c["frac_null_fit_ok"]) for c in cov], .4, color="0.45", label="Method 3 / fitted null available")
    ax.bar(xx + .2, [float(c["frac_ng_free_observed_ok"]) for c in cov], .4, color="#17659c", label="NG-free estimate available")
    ax.set_xticks(xx, [n.replace(":", "\n") for n in names], fontsize=8)
    ax.set(ylim=(0, 1.08), ylabel="Fraction of pairs", title="Estimate availability per subject (null-fit failures; R5 NG-free fails)")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1][1]
    labels, vals, errs, cols = [], [], [], []
    for data in ("real", "shifted"):
        for method in METHODS:
            for g in ("Expert", "Novice"):
                r = [c for c in calib if c["data"] == data and c["method"] == method and c["group"] == g]
                if r:
                    labels.append(f"{data}\n{'M3' if method == 'method3_ng' else 'free'}\n{g[:3]}")
                    vals.append(r[0]["subject_mean_flag_rate"]); errs.append(r[0]["subject_se"] if np.isfinite(r[0]["subject_se"]) else 0)
                    cols.append(COLORS[g])
    ax.bar(np.arange(len(vals)), vals, yerr=errs, color=cols, capsize=3)
    ax.axhline(ALPHA, color="r", ls="--", label="nominal 5%")
    ax.set_xticks(np.arange(len(vals)), labels, fontsize=8)
    ax.set(ylabel="Flag rate (p<=.05), subject mean ± SE", title="Calibration: real vs circularly shifted (no cross-ROI coupling)")
    ax.legend(fontsize=8)
    fig.suptitle("Real data: Method 3 (NG) vs NG-free — ETE by group, estimate availability, flag-rate calibration", fontsize=15)
    fig.supxlabel("Unit = subject (7 Expert vs 6 Novice; NG-free 5 Novice). Exploratory: no calibrated real-data null. "
                  f"Shifted control = independent circular shift per ROI (keeps autocorrelation, destroys coupling); {len(SHIFT_DIRS)} shift seed(s), first window per trial.",
                  fontsize=9)
    path = OUT / "group_ete_panel_coverage_flag_rate.png"
    fig.savefig(path, dpi=160)
    print(f"wrote {path}")


def cp_figure(calib):
    """Calibration (real vs shifted flag rate) and estimate availability for NG-free vs CP arms."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    ax = axes[0]
    labels, vals, errs, cols = [], [], [], []
    short = {"ng_free": "free", "ng_free_cp2": "CP2", "ng_free_cp3": "CP3"}
    for data in ("real", "shifted"):
        for method in CP_METHODS:
            for g in ("Expert", "Novice"):
                r = [c for c in calib if c["data"] == data and c["method"] == method and c["group"] == g]
                if r:
                    labels.append(f"{data}\n{short[method]}\n{g[:3]}")
                    vals.append(r[0]["subject_mean_flag_rate"])
                    errs.append(r[0]["subject_se"] if np.isfinite(r[0]["subject_se"]) else 0)
                    cols.append(COLORS[g])
    ax.bar(np.arange(len(vals)), vals, yerr=errs, color=cols, capsize=3)
    ax.axhline(ALPHA, color="r", ls="--", label="nominal 5%")
    ax.set_xticks(np.arange(len(vals)), labels, fontsize=8)
    ax.set(ylabel="Flag rate (p<=.05), subject mean ± SE", title="Calibration: real vs circularly shifted control")
    ax.legend(fontsize=8)
    ax = axes[1]
    cov = list(csv.DictReader((OUT / "coverage_cp_by_subject.csv").open()))
    xx = np.arange(len(cov))
    ax.bar(xx - .2, [float(c["frac_null_fit_ok"]) for c in cov], .4, color="0.45", label="fitted null available (Method 3 fitter)")
    ax.bar(xx + .2, [float(c["frac_ng_free_cp2_observed_ok"]) for c in cov], .4, color="#c4571a", label="CP estimate available")
    ax.set_xticks(xx, [c["subject"].replace(":", "\n") for c in cov], fontsize=8)
    ax.set(ylim=(0, 1.08), ylabel="Fraction of pairs", title="Availability per subject")
    ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Real data: NG-free vs CP-compressed conditioners (flag-rate calibration, availability)", fontsize=14)
    fig.supxlabel("Unit = subject. Exploratory: no calibrated real-data null. Null availability is set by the Method-3 target fitter, "
                  f"not by conditioner compression. Shifted control: {len(SHIFT_DIRS)} seed(s), first window per trial.", fontsize=9)
    path = OUT / "group_ete_panel_cp_flag_rate.png"
    fig.savefig(path, dpi=160)
    print(f"wrote {path}")


def main():
    import sys
    groups = subjects()
    if "--cp" in sys.argv:  # CP comparison: separate files, frozen two-arm outputs untouched
        h1_table(groups, CP_METHODS, "group_stats_h1_expert_vs_novice_cp.csv")
        calib = calibration_table(groups, CP_METHODS, "calibration_flag_rate_real_vs_shifted_cp.csv")
        cp_figure(calib)
        return
    h1_table(groups)
    calib = calibration_table(groups)
    figure(groups, calib)


if __name__ == "__main__":
    main()
