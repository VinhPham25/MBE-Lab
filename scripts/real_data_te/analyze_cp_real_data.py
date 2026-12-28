"""Real-data CP acceptance analysis (research code, read-only on npz).

Writes to outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free/:
  cp_acceptance_flag_rate_by_seed.csv   per run (real, shifted seeds) x arm x group, Wilson 95% CI
  cp_acceptance_arm_agreement.csv       paired window-level agreement of CP arms vs NG-free full (real data)
  cp_acceptance_real_vs_shifted_paired.csv  per-subject real minus shifted flag rate (Wilcoxon) + mean ETE by group
Usage (from scripts/): ../.venv/bin/python real_data_te/analyze_cp_real_data.py
"""
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free"
ARMS = ["method3_ng", "ng_free", "ng_free_cp2", "ng_free_cp3"]
ALPHA = 0.05
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
GROUPS = {g: cfg["stage_e_transfer_entropy"]["subjects"][g] for g in ("Expert", "Novice")}
RUNS = {"real": OUT, **{f"shifted_seed_{n}": OUT / "shifted_null" / f"seed_{n}" for n in (1, 2, 3)}}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(directory, arm, sub):
    path = directory / f"sub-{sub}_{arm}_connectivity.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    te, ete, p = [], [], []
    for t in d["trial_ids"]:
        te.append(d[f"{t}_connectivity"]); ete.append(d[f"{t}_ete_connectivity"]); p.append(d[f"{t}_p_value"])
    return np.hstack(te), np.hstack(ete), np.hstack(p)


rows = []
for run, directory in RUNS.items():
    for arm in ARMS:
        agg = {"All": [0, 0, 0]}
        for g, subs in GROUPS.items():
            k = n = tot = 0
            for s in subs:
                r = load(directory, arm, s)
                if r is None:
                    continue
                p = r[2]
                ok = np.isfinite(p)
                k += int((p[ok] <= ALPHA).sum()); n += int(ok.sum()); tot += p.size
            agg[g] = [k, n, tot]
            agg["All"] = [a + b for a, b in zip(agg["All"], [k, n, tot])]
        for g, (k, n, tot) in agg.items():
            lo, hi = wilson(k, n)
            pb = stats.binomtest(k, n, ALPHA).pvalue if n else np.nan
            rows.append(dict(run=run, arm=arm, group=g, n_tests=n, n_flagged=k, flag_rate=k / n if n else np.nan,
                             ci_lo=lo, ci_hi=hi, binom_p_vs_0p05=pb, frac_p_available=n / tot if tot else np.nan))
with (OUT / "cp_acceptance_flag_rate_by_seed.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("flag rate (pooled, both groups; nominal 0.05):")
for r in rows:
    if r["group"] == "All":
        print(f"  {r['run']:15s} {r['arm']:12s} {r['n_flagged']:3d}/{r['n_tests']:4d}={r['flag_rate']:.3f} "
              f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}] binom p={r['binom_p_vs_0p05']:.3f}")

# paired agreement on real data (window x pair level, only where both arms have a finite estimate)
agree = []
subs_all = [s for v in GROUPS.values() for s in v]
for ref in ("ng_free",):
    for arm in ("ng_free_cp2", "ng_free_cp3"):
        T0, T1, E0, E1, P0, P1 = [], [], [], [], [], []
        for s in subs_all:
            a, b = load(OUT, ref, s), load(OUT, arm, s)
            if a is None or b is None:
                continue
            T0.append(a[0].ravel()); T1.append(b[0].ravel()); E0.append(a[1].ravel()); E1.append(b[1].ravel())
            P0.append(a[2].ravel()); P1.append(b[2].ravel())
        T0, T1, E0, E1, P0, P1 = map(np.concatenate, (T0, T1, E0, E1, P0, P1))
        m = np.isfinite(T0) & np.isfinite(T1)
        mp = np.isfinite(P0) & np.isfinite(P1)
        f0, f1 = P0[mp] <= ALPHA, P1[mp] <= ALPHA
        agree.append(dict(ref=ref, arm=arm, n_estimates=int(m.sum()),
                          spearman_te=stats.spearmanr(T0[m], T1[m])[0], pearson_te=stats.pearsonr(T0[m], T1[m])[0],
                          mean_te_ref=T0[m].mean(), mean_te_arm=T1[m].mean(), mean_diff_arm_minus_ref=(T1[m] - T0[m]).mean(),
                          n_pvals=int(mp.sum()), flag_ref=int(f0.sum()), flag_arm=int(f1.sum()),
                          flag_both=int((f0 & f1).sum()), flag_agreement=float((f0 == f1).mean()),
                          spearman_p=stats.spearmanr(P0[mp], P1[mp])[0]))
with (OUT / "cp_acceptance_arm_agreement.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(agree[0])); w.writeheader(); w.writerows(agree)
print("\nagreement vs NG-free full (real):")
for a in agree:
    print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in a.items()))

# per-subject paired real vs shifted (mean over 3 seeds), Wilcoxon, + group mean ETE
def subj_rate(directory, arm, s):
    r = load(directory, arm, s)
    if r is None:
        return np.nan
    p = r[2]; ok = np.isfinite(p)
    return (p[ok] <= ALPHA).mean() if ok.any() else np.nan


paired = []
for arm in ARMS:
    d = []
    for s in subs_all:
        real = subj_rate(OUT, arm, s)
        sh = np.nanmean([subj_rate(RUNS[f"shifted_seed_{n}"], arm, s) for n in (1, 2, 3)])
        if np.isfinite(real) and np.isfinite(sh):
            d.append(real - sh)
    d = np.array(d)
    w = stats.wilcoxon(d) if len(d) > 5 else None
    ete = {g: np.nanmean(np.concatenate([np.where(np.isfinite(load(OUT, arm, s)[2]), load(OUT, arm, s)[1], np.nan).ravel()
                                         for s in subs if load(OUT, arm, s) is not None])) for g, subs in GROUPS.items()}
    paired.append(dict(arm=arm, n_subjects=len(d), mean_real_minus_shifted_pp=100 * d.mean(),
                       wilcoxon_p=w.pvalue if w else np.nan, mean_ete_expert=ete["Expert"], mean_ete_novice=ete["Novice"]))
with (OUT / "cp_acceptance_real_vs_shifted_paired.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)
print("\nreal minus shifted per subject (paired) + mean ETE (windows with null):")
for r in paired:
    print("  " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
