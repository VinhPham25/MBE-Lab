"""Subject-level data quality versus unavailable fitted nulls; Expert/Novice availability imbalance.

Reads (never writes) existing outputs: coverage_pairs.csv, the saved real-data npz files, Stage A QA tables,
and the audit tables written by `audit_preprocessing_te.py` (run that first).

Writes -> outputs/stage_e_transfer_entropy/expert-novice/real_data_audit/
  subject_quality_vs_null_availability.csv   one row per subject
  null_availability_pair_auc.csv              per feature: how well it separates failed from available pair tests
  null_availability_group_sensitivity.csv     flag-rate / ETE group comparison under availability sensitivity cases
  group_roi_panel_null_availability_vs_quality.png

Run (from scripts/):  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python real_data_te/audit_subject_quality.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import mannwhitneyu, spearmanr

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import CANONICAL, LABELS, ROOT  # noqa: E402

REAL = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free"
AUDIT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_audit"
QA = ROOT / "outputs/stage_a_qa"
ARMS = ("method3_ng", "ng_free", "ng_free_cp2")
ALPHA = 0.05
FEATURES = ["r1_envelope", "delay_1e_envelope", "n_eff_envelope", "f95_envelope_hz", "dc_ratio",
            "env_pc1_share", "sig_pc1_share", "env_mean_abs_corr", "spike_max_z", "corr_env_abs_signal"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def subject_arm_stats(subject, arm):
    path = REAL / f"sub-{subject}_{arm}_connectivity.npz"
    if not path.exists():
        return dict(tests=0, available=0, flags=0, mean_ete=np.nan, mean_raw=np.nan)
    d = np.load(path, allow_pickle=True)
    p = np.concatenate([d[f"{t}_p_value"].ravel() for t in d["trial_ids"]])
    e = np.concatenate([d[f"{t}_ete_connectivity"].ravel() for t in d["trial_ids"]])
    r = np.concatenate([d[f"{t}_connectivity"].ravel() for t in d["trial_ids"]])
    ok = np.isfinite(p)
    return dict(tests=int(np.sum(np.isfinite(r))), available=int(ok.sum()), flags=int(np.sum(p[ok] <= ALPHA)),
                mean_ete=float(np.mean(e[ok])) if ok.any() else np.nan,
                mean_raw=float(np.mean(r[np.isfinite(r)])) if np.isfinite(r).any() else np.nan)


def auc(pos, neg):
    """P(feature_in_failed > feature_in_available) with ties split; plus Mann-Whitney p."""
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan
    u, p = mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg))), float(p)


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    groups = {g: cfg["stage_e_transfer_entropy"]["subjects"][g] for g in ("Expert", "Novice")}
    group_of = {s: g for g, ss in groups.items() for s in ss}
    cov = pd.read_csv(REAL / "coverage_pairs.csv")
    wf = pd.read_csv(AUDIT / "window_features.csv")
    rec = pd.read_csv(AUDIT / "subject_recording_checks.csv").set_index("subject")
    qa = pd.read_csv(QA / "qa_reports/expert_novice_full_report/expert_novice_subject_stats.csv").set_index("subject_id")

    # ---- subject table -------------------------------------------------------------------
    rows = []
    for s, g in group_of.items():
        c = cov[cov.subject == s]
        w = wf[wf.subject == s]
        theiler = int(c.theiler.iloc[0])
        aligned = float(c.aligned_rows.median())
        eligible_central = max(0.0, aligned - (2 * theiler + 1))
        row = dict(subject=s, group=g, n_windows=int(c[["trial", "window"]].drop_duplicates().shape[0]),
                   n_pair_tests=len(c), null_fit_ok=float(c.fit_ok.mean()), theiler=theiler,
                   median_aligned_rows=aligned, eligible_neighbors_central_point=eligible_central,
                   duration_s=float(rec.loc[s, "duration_s"]), in_trial_fraction=float(rec.loc[s, "in_trial_fraction"]),
                   n_rois=int(w.roi.nunique()),
                   snr_median_db=float(qa.loc[s, "snr_median"]) if s in qa.index else np.nan,
                   qa_motion_mean=float(qa.loc[s, "motion_mean"]) if s in qa.index else np.nan,
                   power_frac_gt0p5=float(rec.loc[s, "power_frac_gt0p5"]),
                   f95_signal_hz=float(rec.loc[s, "f95_signal_hz_recording"]))
        for f in FEATURES:
            row[f"median_{f}"] = float(w[f].median())
        row["rpPFC_target_null_ok"] = float(c[c.target == "RPFC"].fit_ok.mean()) if (c.target == "RPFC").any() else np.nan
        for arm in ARMS:
            st = subject_arm_stats(s, arm)
            row.update({f"{arm}_{k}": v for k, v in st.items()})
            row[f"{arm}_flag_rate"] = st["flags"] / st["available"] if st["available"] else np.nan
            row[f"{arm}_p_available_frac"] = st["available"] / st["tests"] if st["tests"] else np.nan
        rows.append(row)
    sub = pd.DataFrame(rows)
    sub.to_csv(AUDIT / "subject_quality_vs_null_availability.csv", index=False)

    # ---- subject-level correlation of null availability with data properties --------------------
    corr_rows = []
    for col in [c for c in sub.columns if c.startswith("median_")] + ["theiler", "eligible_neighbors_central_point",
                "duration_s", "in_trial_fraction", "power_frac_gt0p5", "f95_signal_hz", "snr_median_db", "qa_motion_mean"]:
        ok = sub[[col, "null_fit_ok"]].dropna()
        rho, p = spearmanr(ok[col], ok["null_fit_ok"]) if len(ok) > 3 else (np.nan, np.nan)
        corr_rows.append(dict(level="subject (n=13)", feature=col, spearman_vs_null_availability=rho, p=p, n=len(ok)))

    # ---- pair-level: which window/target features separate failed from available pair tests ------
    target = wf.rename(columns={f: f"tgt_{f}" for f in FEATURES}).rename(columns={"roi": "target"})
    keep = ["subject", "trial", "window", "target"] + [f"tgt_{f}" for f in FEATURES]
    m = cov.merge(target[keep], on=["subject", "trial", "window", "target"], how="left")
    miss = int(m["tgt_r1_envelope"].isna().sum())
    pair_rows = []
    for f in FEATURES:
        col = f"tgt_{f}"
        a, p = auc(m.loc[~m.fit_ok, col].dropna().values, m.loc[m.fit_ok, col].dropna().values)
        pair_rows.append(dict(feature=f"target ROI {f}", auc_failed_gt_available=a, p=p,
                              n_failed=int((~m.fit_ok).sum()), n_available=int(m.fit_ok.sum())))
    # window-level: failure rate per window vs the window's shared-physiology share
    win = m.groupby(["subject", "trial", "window"]).agg(fail_rate=("fit_ok", lambda v: 1 - v.mean()),
                                                         env_pc1=("tgt_env_pc1_share", "first"),
                                                         sig_pc1=("tgt_sig_pc1_share", "first")).reset_index()
    for f in ("env_pc1", "sig_pc1"):
        rho, p = spearmanr(win[f], win["fail_rate"])
        pair_rows.append(dict(feature=f"window {f} vs window failure rate (Spearman rho)",
                              auc_failed_gt_available=rho, p=p, n_failed=len(win), n_available=np.nan))
    pd.DataFrame(pair_rows).to_csv(AUDIT / "null_availability_pair_auc.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(AUDIT / "null_availability_subject_correlations.csv", index=False)

    # logistic: failure ~ target envelope persistence + group (are groups different once persistence is known?)
    import statsmodels.api as sm
    lg = m.dropna(subset=["tgt_r1_envelope"]).copy()
    lg["fail"] = (~lg.fit_ok).astype(int)
    lg["expert"] = (lg.group == "Expert").astype(int)
    lg["log_delay"] = np.log(lg["tgt_delay_1e_envelope"].clip(lower=1))   # envelope persistence (1/e delay)
    lg["log_f95"] = np.log(lg["tgt_f95_envelope_hz"])                      # envelope bandwidth
    res = {}
    for name, cols in (("group only", ["expert"]), ("log delay only", ["log_delay"]),
                       ("log f95 only", ["log_f95"]), ("log delay + group", ["log_delay", "expert"]),
                       ("log f95 + group", ["log_f95", "expert"])):
        fit = sm.Logit(lg["fail"], sm.add_constant(lg[cols])).fit(disp=0, cov_type="cluster",
                                                                  cov_kwds={"groups": pd.factorize(lg.subject)[0]})
        res[name] = {c: (float(fit.params[c]), float(fit.pvalues[c])) for c in cols}
        res[name]["pseudo_r2"] = float(fit.prsquared)
    res["note"] = ("cluster-robust SE with 13 subject clusters is optimistic; windows and pairs within a "
                   "subject are not independent; descriptive only")
    (AUDIT / "null_availability_logistic.json").write_text(json.dumps(res, indent=2))

    # ---- group imbalance sensitivity (flag rate, mean ETE) --------------------------------------
    cases = {
        "all 13 subjects": [],
        "drop R9, R12, A2 (unstable-null subjects)": ["R9", "R12", "A2"],
        "drop R3 (envelope near white noise)": ["R3"],
        "drop R3, R9, R12, A2": ["R3", "R9", "R12", "A2"],
        "drop R5 (no KSG estimate)": ["R5"],
        "drop R11, R2 (missing ROIs)": ["R11", "R2"],
    }
    srows = []
    for arm in ARMS:
        for name, drop in cases.items():
            line = dict(arm=arm, case=name)
            per_group = {}
            for g in ("Expert", "Novice"):
                ss = sub[(sub.group == g) & (~sub.subject.isin(drop)) & (sub[f"{arm}_available"] > 0)]
                k, n = int(ss[f"{arm}_flags"].sum()), int(ss[f"{arm}_available"].sum())
                lo, hi = wilson(k, n)
                per_group[g] = ss
                line.update({f"{g}_n_subjects": len(ss), f"{g}_flags": k, f"{g}_tests": n,
                             f"{g}_pooled_flag_rate": k / n if n else np.nan, f"{g}_ci_lo": lo, f"{g}_ci_hi": hi,
                             f"{g}_subject_mean_flag_rate": float(ss[f"{arm}_flag_rate"].mean()),
                             f"{g}_subject_mean_ete": float(ss[f"{arm}_mean_ete"].mean())})
            e, n_ = per_group["Expert"], per_group["Novice"]
            for key in ("flag_rate", "mean_ete"):
                a_, b_ = e[f"{arm}_{key}"].dropna(), n_[f"{arm}_{key}"].dropna()
                line[f"MWU_p_{key}"] = float(mannwhitneyu(a_, b_, alternative="two-sided").pvalue) \
                    if len(a_) > 1 and len(b_) > 1 else np.nan
            srows.append(line)
    pd.DataFrame(srows).to_csv(AUDIT / "null_availability_group_sensitivity.csv", index=False)

    # Manski-style bounds for pooled flag rate under unknown missing outcomes (method3 arm: tests with an estimate)
    bound_rows = []
    for arm in ARMS:
        for g in ("Expert", "Novice"):
            ss = sub[(sub.group == g)]
            tests, avail, flags = int(ss[f"{arm}_tests"].sum()), int(ss[f"{arm}_available"].sum()), int(ss[f"{arm}_flags"].sum())
            lo = flags / tests if tests else np.nan
            hi = (flags + tests - avail) / tests if tests else np.nan
            bound_rows.append(dict(arm=arm, group=g, tests_with_estimate=tests, tests_with_null=avail,
                                   missing_fraction=1 - avail / tests if tests else np.nan,
                                   observed_flag_rate=flags / avail if avail else np.nan,
                                   bound_all_missing_unflagged=lo, bound_all_missing_flagged=hi))
    pd.DataFrame(bound_rows).to_csv(AUDIT / "null_availability_manski_bounds.csv", index=False)

    # availability by group, per-pair and per-subject
    avail_rows = []
    for g in ("Expert", "Novice"):
        c = cov[cov.group == g]
        s_ = sub[sub.group == g].null_fit_ok
        avail_rows.append(dict(group=g, pair_level=float(c.fit_ok.mean()), n_pair_tests=len(c),
                               subject_mean=float(s_.mean()), subject_median=float(s_.median())))
    e_, n_ = sub[sub.group == "Expert"].null_fit_ok, sub[sub.group == "Novice"].null_fit_ok
    for r in avail_rows:
        r["MWU_p_subject_level_availability"] = float(mannwhitneyu(e_, n_, alternative="two-sided").pvalue)
    pd.DataFrame(avail_rows).to_csv(AUDIT / "null_availability_by_group.csv", index=False)
    print(pd.DataFrame(avail_rows).round(3).to_string())
    print(json.dumps(res, indent=1))
    print(f"unmatched window-feature rows: {miss}")
    plot(sub, pd.DataFrame(pair_rows), pd.DataFrame(srows))


def plot(sub, pair, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {"Expert": "tab:red", "Novice": "tab:blue"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for _, r in sub.iterrows():
        ax[0].scatter(r["median_delay_1e_envelope"], r["null_fit_ok"], c=color[r["group"]], s=60)
        ax[0].annotate(r["subject"], (r["median_delay_1e_envelope"], r["null_fit_ok"]), fontsize=8,
                       xytext=(3, 3), textcoords="offset points")
        ax[1].scatter(r["median_env_pc1_share"], r["null_fit_ok"], c=color[r["group"]], s=60)
        ax[1].annotate(r["subject"], (r["median_env_pc1_share"], r["null_fit_ok"]), fontsize=8,
                       xytext=(3, 3), textcoords="offset points")
    ax[0].set(xlabel="median envelope 1/e delay (samples)", ylabel="fitted-null availability",
              title="Persistence vs availability (per subject)")
    ax[1].set(xlabel="median envelope PC1 share across ROIs", ylabel="fitted-null availability",
              title="Shared physiology vs availability")
    for g, c in color.items():
        ax[0].scatter([], [], c=c, label=g)
    ax[0].legend()
    s = sens[sens.arm == "ng_free"]
    x = np.arange(len(s))
    ax[2].bar(x - 0.2, s["Expert_pooled_flag_rate"], 0.4, color="tab:red", label="Expert")
    ax[2].bar(x + 0.2, s["Novice_pooled_flag_rate"], 0.4, color="tab:blue", label="Novice")
    ax[2].axhline(ALPHA, ls="--", c="k", lw=1)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([c.replace(" (", "\n(") for c in s["case"]], rotation=60, ha="right", fontsize=7)
    ax[2].set(ylabel="pooled flag rate (NG-free)", title="Group flag rate under subject exclusions (dashed = 5%)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(AUDIT / "group_roi_panel_null_availability_vs_quality.png", dpi=140)


if __name__ == "__main__":
    main()
