"""Audit of how short-channel regression changes high-frequency content of the long channels.

Stage B (code/stage_b_preprocessing/06_ols_regression.py, method 2) regresses the *mean of all short channels*
(`np.nanmean` over every short channel, bad ones included) out of each long channel.  A short channel dominated by
broadband noise therefore leaks a scaled copy of that noise into every long channel.

For each analyzed subject this script compares the saved MBLL output (input to OLS) with the saved OLS output
(= the file Stage E reads), HbO only:
  * share of power above 0.5 Hz per short channel, and whether that channel is listed in info['bads'];
  * absolute power above 0.5 Hz of the good (non-bad) long channels before and after OLS (median over them);
  * the same power share for the mean-short regressor.
Read-only: it never writes into outputs/stage_b_processed.
Also re-runs only the in-memory B6 regression with bad short channels dropped (counterfactual).
Writes real_data_audit/short_channel_contamination.csv and short_channel_counterfactual.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import mne  # noqa: E402
from scipy.signal import welch  # noqa: E402

from real_data_te.run_real_data_te import ROOT  # noqa: E402

B = ROOT / "outputs/stage_b_processed"
OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_audit"
SUBJECTS = ["A1", "A2", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R11", "R12"]
CUT_HZ, NOISY_FRAC = 0.5, 0.5


def hf_stats(x, fs):
    f, p = welch(x, fs=fs, nperseg=min(1024, x.shape[-1] // 4), axis=-1)
    return p[..., f > CUT_HZ].sum(-1), p.sum(-1)


def counterfactual(subject, ols_mod):
    """Re-run only the B6 regression in memory with bad short channels removed from the mean-short regressor."""
    m = mne.io.read_raw_fif(B / f"mbll/{subject}/{subject}_haemo_raw.fif", preload=True, verbose=False)
    o = mne.io.read_raw_fif(B / f"ols_regression/{subject}/{subject}_ols_haemo_raw.fif", preload=True, verbose=False)
    dists = mne.preprocessing.nirs.source_detector_distances(m.info) * 1000.0
    params = ols_mod.get_glm_params()
    bads = set(m.info["bads"])
    short_bad = [n for n, d in zip(m.ch_names, dists) if d < params.short_sep_threshold_mm and n in bads]
    keep = [n for n in m.ch_names if n not in short_bad]
    fixed, *_ = ols_mod.apply_glm_regression(m.copy().pick(keep), params, verbose=False)
    fs = m.info["sfreq"]
    good = [n for n, d in zip(keep, dists[[m.ch_names.index(k) for k in keep]])
            if n.endswith("hbo") and d >= params.short_sep_threshold_mm and n not in bads]
    sel = lambda raw: raw.get_data(picks=good)
    out = {}
    for tag, d in (("mbll_input", sel(m)), ("original_ols", sel(o)), ("bad_shorts_excluded", sel(fixed))):
        hf, tot = hf_stats(d, fs)
        out[f"hf_share_{tag}"] = float(np.median(hf / tot))
    return dict(subject=subject, n_bad_short_removed=len(short_bad), n_good_long_hbo=len(good), **out,
                corr_with_original_ols=float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(sel(o), sel(fixed))])))


def main():
    warnings.filterwarnings("ignore")
    mne.set_log_level("ERROR")
    rows = []
    for s in SUBJECTS:
        m = mne.io.read_raw_fif(B / f"mbll/{s}/{s}_haemo_raw.fif", preload=True, verbose=False)
        o = mne.io.read_raw_fif(B / f"ols_regression/{s}/{s}_ols_haemo_raw.fif", preload=True, verbose=False)
        fs = m.info["sfreq"]
        names = m.ch_names
        hbo = [i for i, n in enumerate(names) if n.endswith("hbo")]
        d1, d2 = m.get_data(), o.get_data()
        short = [i for i in hbo if np.allclose(d1[i], d2[i])]
        bads = set(m.info["bads"])
        long_all = [i for i in hbo if i not in short]
        long = [i for i in long_all if names[i] not in bads]  # channels that can enter an ROI mean
        ok = lambda i: np.isfinite(d1[i]).all() and d1[i].std() > 0
        short = [i for i in short if ok(i)]
        hf_s, tot_s = hf_stats(d1[short], fs)
        noisy = [i for i, h, t in zip(short, hf_s, tot_s) if h / t > NOISY_FRAC]
        hf_m, tot_m = hf_stats(d1[long], fs)
        hf_o, tot_o = hf_stats(d2[long], fs)
        mean_hf, mean_tot = hf_stats(np.nanmean(d1[short], 0), fs)
        mean_clean_hf, mean_clean_tot = hf_stats(np.nanmean(d1[[i for i in short if i not in noisy]], 0), fs) \
            if len(noisy) < len(short) else (np.nan, np.nan)
        rows.append(dict(
            subject=s, n_long_good=len(long), n_long_bad=len(long_all) - len(long), n_short=len(short), n_short_noisy=len(noisy),
            noisy_short_channels=" ".join(names[i] for i in noisy),
            noisy_short_flagged_bad=sum(names[i] in bads for i in noisy),
            mean_short_hf_share=float(mean_hf / mean_tot),
            mean_short_excl_noisy_hf_share=float(mean_clean_hf / mean_clean_tot) if np.isfinite(mean_clean_hf) else np.nan,
            long_hf_share_before_ols=float(np.median(hf_m / tot_m)),
            long_hf_share_after_ols=float(np.median(hf_o / tot_o)),
            long_hf_power_before_ols=float(np.median(hf_m)), long_hf_power_after_ols=float(np.median(hf_o)),
            hf_power_ratio_after_over_before=float(np.median(hf_o) / np.median(hf_m)),
            long_std_ratio_after_over_before=float(np.median(d2[long].std(1) / d1[long].std(1)))))
        print(rows[-1]["subject"], rows[-1]["n_short_noisy"], round(rows[-1]["hf_power_ratio_after_over_before"], 2))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "short_channel_contamination.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["noisy_short_channels"]).round(4).to_string())
    import importlib.util
    spec = importlib.util.spec_from_file_location("ols_b6", ROOT / "code/stage_b_preprocessing/06_ols_regression.py")
    ols_mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "code/stage_b_preprocessing"))
    spec.loader.exec_module(ols_mod)
    cf = pd.DataFrame([counterfactual(s, ols_mod) for s in df[df.n_short_noisy > 0].subject])
    cf.to_csv(OUT / "short_channel_counterfactual.csv", index=False)
    print(cf.round(4).to_string())


if __name__ == "__main__":
    main()
