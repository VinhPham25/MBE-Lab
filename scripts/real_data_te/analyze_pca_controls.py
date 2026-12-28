"""Real-data PCA2/PCA3 control analysis (research code, read-only on npz).

Question (entry 05 open item): are CP's more negative raw TE (about -0.022 vs -0.004 for NG-free), its flag rate and
its null-level behaviour specific to CP, or shared with a PCA compression of the same size?

Reads sub-*_{arm}_connectivity.npz for method3_ng, ng_free, ng_free_cp2/3, ng_free_pca2/3 (missing arms are skipped)
from the real run and the 3 shifted-null seeds, and writes, next to them,
  pca_control_flag_rate_by_seed.csv     run x arm x group flag rate with Wilson CI (all six arms)
  pca_control_raw_te_offset.csv         mean raw TE / ETE / null mean per arm x group (real run) and per shifted run
  pca_control_arm_agreement.csv         paired window x pair comparison of selected arm pairs (real run)
  pca_control_real_vs_shifted_paired.csv  per-subject real minus shifted flag rate (Wilcoxon)
  pca_control_h1_expert_vs_novice.csv   subject-mean ETE and raw TE, Mann-Whitney per connection, BH-FDR (per arm)
Usage (from scripts/):  ../.venv/bin/python real_data_te/analyze_pca_controls.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import CANONICAL, PAIRS, ROOT  # noqa: E402
import yaml  # noqa: E402

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free"
ARMS = ["method3_ng", "ng_free", "ng_free_cp2", "ng_free_cp3", "ng_free_pca2", "ng_free_pca3"]
ALPHA = 0.05
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
GROUPS = {g: cfg["stage_e_transfer_entropy"]["subjects"][g] for g in ("Expert", "Novice")}
RUNS = {"real": OUT, **{f"shifted_seed_{n}": OUT / "shifted_null" / f"seed_{n}" for n in (1, 2, 3)}}
ROIS = list(CANONICAL)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(directory, arm, sub):
    path = directory / f"sub-{sub}_{arm}_connectivity.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    keys = {"te": "connectivity", "ete": "ete_connectivity", "p": "p_value", "null": "null_mean"}
    out = {}
    for k, suffix in keys.items():
        parts = [d[f"{t}_{suffix}"] for t in d["trial_ids"] if f"{t}_{suffix}" in d.files]
        out[k] = np.hstack(parts) if parts else None
    return out


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    o = np.argsort(p[ok])
    r = p[ok][o] * ok.sum() / (np.arange(ok.sum()) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[o] = np.minimum(r, 1)
    q[ok] = tmp
    return q


def arms_present(directory):
    return [a for a in ARMS if any((directory / f"sub-{s}_{a}_connectivity.npz").exists() for g in GROUPS.values() for s in g)]


def main():
    subs_all = [s for v in GROUPS.values() for s in v]
    group_of = {s: g for g, v in GROUPS.items() for s in v}
    flag_rows, offset_rows = [], []
    for run, directory in RUNS.items():
        for arm in arms_present(directory):
            for g in ("All", *GROUPS):
                subs = subs_all if g == "All" else GROUPS[g]
                k = n = tot = 0
                te, ete, nul = [], [], []
                for s in subs:
                    r = load(directory, arm, s)
                    if r is None:
                        continue
                    p = r["p"]
                    ok = np.isfinite(p)
                    k += int((p[ok] <= ALPHA).sum()); n += int(ok.sum()); tot += p.size
                    te.append(r["te"].ravel()); ete.append(np.where(ok, r["ete"], np.nan).ravel())
                    nul.append(np.where(ok, r["null"], np.nan).ravel()) if r["null"] is not None else None
                lo, hi = wilson(k, n)
                flag_rows.append(dict(run=run, arm=arm, group=g, n_tests=n, n_flagged=k, flag_rate=k / n if n else np.nan,
                                      ci_lo=lo, ci_hi=hi,
                                      binom_p_vs_0p05=stats.binomtest(k, n, ALPHA).pvalue if n else np.nan,
                                      frac_p_available=n / tot if tot else np.nan))
                te = np.concatenate(te) if te else np.array([np.nan])
                ete = np.concatenate(ete) if ete else np.array([np.nan])
                nul = np.concatenate(nul) if nul else np.array([np.nan])
                offset_rows.append(dict(run=run, arm=arm, group=g, n_raw_te=int(np.isfinite(te).sum()),
                                        mean_raw_te=np.nanmean(te), mean_null_mean=np.nanmean(nul),
                                        n_ete=int(np.isfinite(ete).sum()), mean_ete=np.nanmean(ete)))
    pd.DataFrame(flag_rows).to_csv(OUT / "pca_control_flag_rate_by_seed.csv", index=False)
    pd.DataFrame(offset_rows).to_csv(OUT / "pca_control_raw_te_offset.csv", index=False)

    # paired agreement on the real run
    pairs = [("ng_free", "ng_free_pca2"), ("ng_free", "ng_free_pca3"), ("ng_free_pca2", "ng_free_cp2"),
             ("ng_free_pca3", "ng_free_cp3"), ("ng_free", "ng_free_cp2"), ("ng_free", "ng_free_cp3")]
    present = arms_present(OUT)
    ag = []
    for ref, arm in pairs:
        if ref not in present or arm not in present:
            continue
        T0, T1, P0, P1, subj = [], [], [], [], []
        for s in subs_all:
            a, b = load(OUT, ref, s), load(OUT, arm, s)
            if a is None or b is None:
                continue
            T0.append(a["te"].ravel()); T1.append(b["te"].ravel()); P0.append(a["p"].ravel()); P1.append(b["p"].ravel())
            subj += [s] * a["te"].size
        T0, T1, P0, P1 = map(np.concatenate, (T0, T1, P0, P1))
        subj = np.array(subj)
        m = np.isfinite(T0) & np.isfinite(T1)
        mp = np.isfinite(P0) & np.isfinite(P1)
        f0, f1 = P0[mp] <= ALPHA, P1[mp] <= ALPHA
        per_subj = pd.Series((T1 - T0)[m]).groupby(subj[m]).mean()
        ag.append(dict(ref=ref, arm=arm, n_estimates=int(m.sum()), spearman_raw_te=stats.spearmanr(T0[m], T1[m])[0],
                       mean_raw_te_ref=T0[m].mean(), mean_raw_te_arm=T1[m].mean(),
                       mean_diff_arm_minus_ref=(T1 - T0)[m].mean(),
                       subjects_with_arm_lower=int((per_subj < 0).sum()), n_subjects=len(per_subj),
                       n_pvals=int(mp.sum()), flag_ref=int(f0.sum()), flag_arm=int(f1.sum()), flag_both=int((f0 & f1).sum()),
                       flag_agreement=float((f0 == f1).mean())))
    pd.DataFrame(ag).to_csv(OUT / "pca_control_arm_agreement.csv", index=False)

    # per-subject paired real vs shifted
    def subj_rate(directory, arm, s):
        r = load(directory, arm, s)
        if r is None:
            return np.nan
        ok = np.isfinite(r["p"])
        return (r["p"][ok] <= ALPHA).mean() if ok.any() else np.nan

    paired = []
    for arm in present:
        d = []
        for s in subs_all:
            real = subj_rate(OUT, arm, s)
            sh = np.nanmean([subj_rate(RUNS[f"shifted_seed_{n}"], arm, s) for n in (1, 2, 3)])
            if np.isfinite(real) and np.isfinite(sh):
                d.append(real - sh)
        d = np.array(d)
        w = stats.wilcoxon(d) if len(d) > 5 else None
        paired.append(dict(arm=arm, n_subjects=len(d), mean_real_minus_shifted_pp=100 * d.mean() if len(d) else np.nan,
                           wilcoxon_p=w.pvalue if w else np.nan))
    pd.DataFrame(paired).to_csv(OUT / "pca_control_real_vs_shifted_paired.csv", index=False)

    # H1: subject-mean per connection, Mann-Whitney, BH within arm and measure
    h1 = []
    for arm in present:
        for meas in ("ete", "te"):
            rows = []
            for ci, (i, j) in enumerate(PAIRS):
                vals = {g: [] for g in GROUPS}
                for s in subs_all:
                    r = load(OUT, arm, s)
                    if r is None:
                        continue
                    x = r[meas][ci]
                    if meas == "ete":
                        x = np.where(np.isfinite(r["p"][ci]), x, np.nan)
                    if np.isfinite(x).any():
                        vals[group_of[s]].append(np.nanmean(x))
                e, nv = np.array(vals["Expert"]), np.array(vals["Novice"])
                p = stats.mannwhitneyu(e, nv, alternative="two-sided").pvalue if len(e) >= 3 and len(nv) >= 3 else np.nan
                rows.append(dict(arm=arm, measure=meas, connection=f"{ROIS[i]}->{ROIS[j]}", n_expert=len(e), n_novice=len(nv),
                                 mean_expert=e.mean() if len(e) else np.nan, mean_novice=nv.mean() if len(nv) else np.nan,
                                 p_uncorrected=p))
            q = bh([r["p_uncorrected"] for r in rows])
            for r, qq in zip(rows, q):
                r["q_bh"] = qq
            h1 += rows
    h1 = pd.DataFrame(h1)
    h1.to_csv(OUT / "pca_control_h1_expert_vs_novice.csv", index=False)

    pd.set_option("display.width", 220)
    f = pd.DataFrame(flag_rows)
    print(f[f.group == "All"].pivot_table(index="arm", columns="run", values="flag_rate").round(3))
    o = pd.DataFrame(offset_rows)
    print(o[(o.run == "real") & (o.group == "All")][["arm", "mean_raw_te", "mean_null_mean", "mean_ete"]].round(4).to_string())
    print(pd.DataFrame(ag).round(3).to_string())
    print(pd.DataFrame(paired).round(4).to_string())
    print(h1.groupby(["arm", "measure"]).agg(min_p=("p_uncorrected", "min"), min_q=("q_bh", "min"),
                                             n_q05=("q_bh", lambda x: int((x < 0.05).sum()))).round(3))


if __name__ == "__main__":
    main()
