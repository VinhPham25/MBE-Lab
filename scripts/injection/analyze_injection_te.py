"""Summarize the injection experiment (reads records/*.csv and linear_reference_records.csv).

Writes -> outputs/stage_e_transfer_entropy/expert-novice/injection_real_data/
  detection_rate_by_strength.csv      arm x scope x role x strength: tests, availability, flags, rate, Wilson + subject-bootstrap CI
  minimum_detectable_strength.csv     smallest grid strength meeting the pre-registered rule, per arm and scope
  paired_statistic_shift.csv          ETE / raw TE shift versus strength 0 on identical windows, d' = median shift / SD(baseline)
  unavailable_reasons.csv             why estimates are NaN (counts per arm / strength / reason)
  linear_reference_summary.csv        conditional-GC reference: paired statistic shift and baseline flag rate
  group_te_panel_injection_detection_vs_strength.png

Rule (docs/TE_INJECTION_PROTOCOL.md): minimum reliably detected strength = smallest grid strength whose pooled
forward detection rate is >= 50% AND whose Wilson 95% lower bound exceeds the strength-0 flag rate.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import ROOT  # noqa: E402

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/injection_real_data"
UNSTABLE = ("R9", "R12", "A2")
ALPHA = 0.05
ARM_LABEL = {"method3_ng": "Method 3 (NG)", "ng_free": "NG-free", "ng_free_cp2": "CP2"}
NOT_ELIGIBLE = ("roi_not_available_for_subject", "trial shorter than window",
                "no independent training window in another trial")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def load_long(out):
    """Long table with strength-0 baseline replicated for each injected pair (forward and reverse)."""
    files = sorted(glob.glob(str(Path(out) / "records" / "*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base = df[df.role == "baseline"]
    inj = df[(df.role.isin(["forward", "reverse"]))].copy()
    inj["inj_pair"] = inj.inj_src + "-" + inj.inj_tgt
    pairs = sorted(inj.inj_pair.unique())
    rep = []
    for p in pairs:
        s, t = p.split("-")
        for role, (a, b) in (("forward", (s, t)), ("reverse", (t, s))):
            r = base[(base.eval_src == a) & (base.eval_tgt == b)].copy()
            r["inj_pair"], r["role"] = p, role
            rep.append(r)
    return pd.concat([inj] + rep, ignore_index=True), len(files)


def eligible(df):
    reason = df.reason.fillna("")
    return df[~reason.isin(NOT_ELIGIBLE) & (df.arm.fillna("") != "")]


def subject_bootstrap(df, n_boot=2000, seed=0):
    """CI for pooled flag rate by resampling subjects (windows within a subject are not independent)."""
    rng = np.random.default_rng(seed)
    g = df.groupby("subject").agg(k=("flag", "sum"), n=("avail", "sum"))
    g = g[g.n > 0]
    if len(g) < 3:
        return np.nan, np.nan
    vals = []
    flags, n = g.k.values, g.n.values
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        vals.append(flags[i].sum() / n[i].sum())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def detection_table(long):
    d = eligible(long).copy()
    d["avail"] = d.p_value.notna()
    d["flag"] = d.p_value <= ALPHA
    scopes = {"pooled": lambda x: x, "Expert": lambda x: x[x.group == "Expert"],
              "Novice": lambda x: x[x.group == "Novice"],
              "unstable-null subjects (R9, R12, A2)": lambda x: x[x.subject.isin(UNSTABLE)],
              "other subjects": lambda x: x[~x.subject.isin(UNSTABLE)]}
    rows = []
    for arm, ad in d.groupby("arm"):
        for scope, f in scopes.items():
            for role in ("forward", "reverse"):
                for strength, sd in f(ad[ad.role == role]).groupby("strength"):
                    n_tests, n_av, k = len(sd), int(sd.avail.sum()), int(sd.flag.sum())
                    lo, hi = wilson(k, n_av)
                    blo, bhi = subject_bootstrap(sd)
                    rows.append(dict(arm=arm, scope=scope, role=role, strength=strength, tests_with_estimate_possible=n_tests,
                                     tests_with_p=n_av, availability=n_av / n_tests if n_tests else np.nan, flags=k,
                                     flag_rate=k / n_av if n_av else np.nan, wilson_lo=lo, wilson_hi=hi,
                                     subject_boot_lo=blo, subject_boot_hi=bhi, n_subjects=sd.subject.nunique()))
    return pd.DataFrame(rows)


def min_strength(det):
    rows = []
    for (arm, scope), g in det[det.role == "forward"].groupby(["arm", "scope"]):
        base = g[g.strength == 0]
        if base.empty or not np.isfinite(base.flag_rate.iloc[0]):
            continue
        b = float(base.flag_rate.iloc[0])
        ok = g[(g.strength > 0) & (g.flag_rate >= 0.5) & (g.wilson_lo > b)].sort_values("strength")
        best = g[g.strength > 0].sort_values("flag_rate").iloc[-1]
        rows.append(dict(arm=arm, scope=scope, baseline_flag_rate=b,
                         min_reliably_detected_strength=float(ok.strength.iloc[0]) if len(ok) else np.nan,
                         result="met" if len(ok) else "not reached within grid",
                         best_strength_in_grid=float(best.strength), best_flag_rate=float(best.flag_rate),
                         best_wilson_lo=float(best.wilson_lo)))
    return pd.DataFrame(rows)


def paired_shift(long):
    d = eligible(long)
    keys = ["subject", "arm", "inj_pair", "role", "trial"]
    base = d[d.strength == 0].set_index(keys)
    rows = []
    sd = {a: float(g.ete.std()) for a, g in d[(d.strength == 0) & (d.role == "forward")].groupby("arm")}
    sdr = {a: float(g.raw_te.std()) for a, g in d[(d.strength == 0) & (d.role == "forward")].groupby("arm")}
    for (arm, role, strength), g in d[d.strength > 0].groupby(["arm", "role", "strength"]):
        g = g.set_index(keys)
        j = g.join(base[["ete", "raw_te"]], rsuffix="_0", how="inner")
        de, dr = (j.ete - j.ete_0).dropna(), (j.raw_te - j.raw_te_0).dropna()
        rows.append(dict(arm=arm, role=role, strength=strength, n_pairs_ete=len(de), median_delta_ete=float(de.median()),
                         frac_delta_ete_positive=float((de > 0).mean()), dprime_ete=float(de.median() / sd[arm]),
                         n_pairs_raw=len(dr), median_delta_raw_te=float(dr.median()),
                         frac_delta_raw_positive=float((dr > 0).mean()), dprime_raw=float(dr.median() / sdr[arm]),
                         baseline_sd_ete=sd[arm], baseline_sd_raw=sdr[arm]))
    return pd.DataFrame(rows)


def reasons(long):
    d = long[long.p_value.isna() & (long.arm.fillna("") != "")].copy()
    d["reason"] = d.reason.fillna("").str.replace(r"\s+", " ", regex=True)
    d["reason"] = d.reason.str.replace(r"\d+\.\d+", "#", regex=True)
    return d.groupby(["arm", "role", "strength", "reason"]).size().rename("count").reset_index()


def linear_summary(paths):
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths) if Path(p).exists()]
    if not paths:
        return pd.DataFrame()
    lr = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    lr["flag"] = lr.p_value <= ALPHA
    base = lr[lr.role == "baseline"]
    rows = []
    keys = ["subject", "trial", "eval_src", "eval_tgt", "representation", "sampling"]
    b = base.set_index(keys).gc
    for (rep, samp), g in lr.groupby(["representation", "sampling"]):
        bg = base[(base.representation == rep) & (base.sampling == samp)]
        sdv = float(bg.gc.std())
        fwd = g[g.role == "forward"].copy()
        fwd["gc0"] = [b.get((r.subject, r.trial, r.eval_src, r.eval_tgt, r.representation, r.sampling), np.nan)
                      for r in fwd.itertuples()]
        fwd["delta"] = fwd.gc - fwd.gc0
        for strength, s in fwd.groupby("strength"):
            rows.append(dict(representation=rep, sampling=samp, strength=strength, n=int(s.delta.notna().sum()),
                             median_delta_gc=float(s.delta.median()), dprime=float(s.delta.median() / sdv),
                             forward_flag_rate_uncalibrated=float(s.flag.mean()),
                             baseline_flag_rate_uncalibrated=float(bg.flag.mean()), baseline_sd_gc=sdv))
    return pd.DataFrame(rows)


def plot(det, shift, lin, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"method3_ng": "tab:green", "ng_free": "tab:blue", "ng_free_cp2": "tab:red"}
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    panels = [("pooled", "forward"), ("Expert", "forward"), ("Novice", "forward"),
              ("unstable-null subjects (R9, R12, A2)", "forward"), ("pooled", "reverse")]
    for a, (scope, role) in zip(ax.ravel(), panels):
        for arm, c in colors.items():
            g = det[(det.arm == arm) & (det.scope == scope) & (det.role == role)].sort_values("strength")
            if g.empty:
                continue
            x = np.arange(len(g))
            a.plot(x, g.flag_rate, "-o", c=c, label=ARM_LABEL[arm])
            a.fill_between(x, g.subject_boot_lo, g.subject_boot_hi, color=c, alpha=0.12)
        a.axhline(ALPHA, ls="--", c="k", lw=1)
        a.set_xticks(np.arange(len(g)))
        a.set_xticklabels([f"{s:g}" for s in g.strength])
        a.set(xlabel="injected strength (std ratio; 0 = no injection)", ylabel="flag rate (p <= 0.05)",
              title=f"{scope}, {role} pair", ylim=(0, 1))
        a.legend(fontsize=8)
    if len(lin):
        a = ax[1, 2]
        for (rep, samp), g in lin.groupby(["representation", "sampling"]):
            g = g.sort_values("strength")
            a.plot(np.arange(len(g)), g.dprime, "--s" if "oracle" in samp else "-o", label=f"{rep} {samp}")
        a.set_xticks(np.arange(len(g)))
        a.set_xticklabels([f"{s:g}" for s in g.strength])
        a.set(xlabel="injected strength", ylabel="d' = median paired shift / baseline SD",
              title="Linear conditional-GC reference (paired shift)")
        a.set_yscale("symlog")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "group_te_panel_injection_detection_vs_strength.png", dpi=140)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--linear", nargs="*", default=None,
                    help="linear-reference record CSVs (default: linear_reference_records.csv and, if present, "
                         "linear_reference_oracle_records.csv)")
    a = ap.parse_args()
    out = Path(a.out)
    long, n_files = load_long(out)
    print(f"{n_files} record files, {len(long)} long rows")
    det = detection_table(long)
    det.to_csv(out / "detection_rate_by_strength.csv", index=False)
    ms = min_strength(det)
    ms.to_csv(out / "minimum_detectable_strength.csv", index=False)
    shift = paired_shift(long)
    shift.to_csv(out / "paired_statistic_shift.csv", index=False)
    reasons(long).to_csv(out / "unavailable_reasons.csv", index=False)
    lin = linear_summary(a.linear or [out / "linear_reference_records.csv", out / "linear_reference_oracle_records.csv"])
    if len(lin):
        lin.to_csv(out / "linear_reference_summary.csv", index=False)
    plot(det, shift, lin, out)
    pd.set_option("display.width", 220)
    print(det[(det.scope == "pooled") & (det.role == "forward")].pivot_table(
        index="arm", columns="strength", values="flag_rate").round(3))
    print(ms[ms.scope == "pooled"].round(3).to_string())


if __name__ == "__main__":
    main()
