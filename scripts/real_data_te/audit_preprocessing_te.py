"""Audit what actually reaches TE (research only; reads existing outputs, writes only new files).

Outputs -> outputs/stage_e_transfer_entropy/expert-novice/real_data_audit/
  window_features.csv         per TE window x ROI: DC ratio, envelope-vs-|signal|, r1, 1/e delay, bandwidth,
                              effective sample size, spike score; plus cross-ROI correlation / PC1 share
  subject_recording_checks.csv per subject: raw-intensity trailing zeros / flat runs, ROI-level flat runs,
                              cache-vs-FIF re-extraction difference, Stage B motion detection counts,
                              post-rPCA OD window-change percentiles vs the 5 OD threshold, band power
  stage_b_regression_effect.csv ROI cross-correlation / PC1 share before vs after the OLS short-channel step

Windows are exactly the TE windows (`run_real_data_te.process_subject` rule: non-overlapping 1351+1 samples
inside each trial). Nothing here edits Stage A-D outputs or the TE chain.

Run (from scripts/):  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python real_data_te/audit_preprocessing_te.py [--workers 2]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import hilbert, welch

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import CANONICAL, ROOT, TE  # noqa: E402

OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_audit"
STAGE_B = ROOT / "outputs/stage_b_processed"
SFREQ = 25.0


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def acf(x, max_lag):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return a / a[0]


def delay_1_over_e(x, max_lag=None):
    """Lag where the ACF first drops to <= 1/e (same rule as core.compute_embedding_delay)."""
    a = acf(x, max_lag or len(x) // 2)
    below = np.nonzero(a <= 1 / np.e)[0]
    return int(below[0]) if len(below) else int(len(a))


def effective_n(x, max_lag=None):
    """N / (1 + 2 sum rho_k) with the sum truncated at the first non-positive ACF value."""
    n = len(x)
    a = acf(x, max_lag or n // 4)
    nonpos = np.nonzero(a[1:] <= 0)[0]
    stop = (nonpos[0] + 1) if len(nonpos) else len(a)
    return float(n / (1 + 2 * np.sum(a[1:stop])))


def f95(x, fs=SFREQ):
    """Frequency below which 95% of the (mean-removed) power lies."""
    f, p = welch(np.asarray(x, float) - np.mean(x), fs=fs, nperseg=min(len(x), 1024))
    c = np.cumsum(p[1:])
    return float(f[1:][np.searchsorted(c, 0.95 * c[-1])])


def r1(x):
    x = np.asarray(x, float) - np.mean(x)
    return float(x[1:] @ x[:-1] / (x @ x))


def spike_stats(x):
    d = np.diff(x)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d)))
    z = np.abs(d - np.median(d)) / max(sigma, 1e-30)
    return float(z.max()), float(np.mean(z > 6))


def pc1_share(rows):
    rows = rows - rows.mean(axis=1, keepdims=True)
    s = np.linalg.svd(rows / np.maximum(rows.std(axis=1, keepdims=True), 1e-30), compute_uv=False) ** 2
    return float(s[0] / s.sum())


def mean_abs_corr(rows):
    c = np.corrcoef(rows)
    return float(np.mean(np.abs(c[np.triu_indices(len(c), 1)])))


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def tail_zero_run(x):
    nz = np.nonzero(x != 0)[0]
    return int(len(x) - 1 - nz[-1]) if len(nz) else int(len(x))


def window_rows(subject, group, roi_names, data, segments, size, stride):
    rows = []
    for k, (onset, offset) in enumerate(segments):
        Yt = data[:, onset: offset + 1]
        if Yt.shape[1] < size + 1:
            continue
        for w, end in enumerate(range(size, Yt.shape[1], stride), 1):
            W = Yt[:, end - size: end + 1]
            env = np.abs(hilbert(W, axis=1))
            cross = dict(sig_mean_abs_corr=mean_abs_corr(W), sig_pc1_share=pc1_share(W),
                         env_mean_abs_corr=mean_abs_corr(env), env_pc1_share=pc1_share(env))
            for i, name in enumerate(roi_names):
                x, e = W[i], env[i]
                ez = (e - e.mean()) / max(e.std(), 1e-30)
                smax, sfrac = spike_stats(x)
                rows.append(dict(
                    subject=subject, group=group, trial=f"Tr_{k + 1}", window=w, roi=name,
                    dc_ratio=abs(x.mean()) / max(x.std(), 1e-30),
                    corr_env_abs_signal=float(np.corrcoef(e, np.abs(x))[0, 1]),
                    corr_env_signal=float(np.corrcoef(e, x)[0, 1]),
                    r1_signal=r1(x), r1_envelope=r1(e),
                    delay_1e_signal=delay_1_over_e(x), delay_1e_envelope=delay_1_over_e(ez),
                    f95_signal_hz=f95(x), f95_envelope_hz=f95(ez),
                    n_eff_envelope=effective_n(ez), n_eff_signal=effective_n(x),
                    spike_max_z=smax, spike_frac_gt6=sfrac, **cross))
    return rows


def roi_means(raw, roi_mod):
    roi_map = roi_mod_map(raw)
    out = {}
    for roi, chans in roi_map.items():
        if chans:
            out[roi] = np.nanmean(raw.get_data(picks=chans), axis=0)
    return out


def roi_mod_map(raw):
    from stage_d_granger.utils_gc import get_roi_channel_map
    return get_roi_channel_map(raw)


def raw_intensity_checks(subject):
    import mne
    mne.set_log_level("ERROR")
    path = ROOT / f"data/BIDS/Expert-Novice/sub-{subject}/nirs/sub-{subject}_task-ExpNovPatternCutting_nirs.snirf"
    if not path.exists():
        return dict(raw_status="file not found")
    raw = mne.io.read_raw_snirf(path, preload=True, verbose="ERROR")
    d = raw.get_data()
    tails = [tail_zero_run(r) for r in d]
    flat = [longest_run(np.abs(np.diff(r)) < 1e-12 * max(abs(r).max(), 1e-30)) for r in d]
    return dict(raw_status="ok", raw_sfreq=float(raw.info["sfreq"]), raw_n_samples=int(d.shape[1]),
                raw_n_channels=int(d.shape[0]), raw_max_tail_zero_run=int(max(tails)),
                raw_channels_with_tail_zeros=int(sum(t > 0 for t in tails)),
                raw_zero_fraction=float(np.mean(d == 0)), raw_longest_flat_run=int(max(flat)))


def stage_b_motion(subject):
    out = {}
    f = STAGE_B / f"rPCA_correction/{subject}/{subject}_rpca_summary.json"
    if f.exists():
        d = json.loads(f.read_text())
        out.update(rpca_n_flagged_initial=d.get("n_flagged_initial"), rpca_iterations=d.get("n_iterations"),
                   rpca_components_used=d.get("n_components_used"),
                   rpca_variance_removed_pct=d.get("variance_removed_pct"))
    m = STAGE_B / f"motion_correction/{subject}/{subject}_motion_stats.csv"
    if m.exists():
        import pandas as pd
        d = pd.read_csv(m)
        out.update(motion_flagged_samples_total=int(d.n_flagged.sum()),
                   motion_max_pct_corrupted_channel=float(d.pct_corrupted.max()))
    return out


def od_change_percentiles(subject, window_s=0.5):
    """99.99th percentile of the max |OD change| within the 0.5 s detection window vs the 5 OD threshold."""
    import mne
    mne.set_log_level("ERROR")
    f = STAGE_B / f"rPCA_correction/{subject}/{subject}_od_corrected_rpca_raw.fif"
    if not f.exists():
        return {}
    raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR")
    od = raw.get_data()
    w = int(round(window_s * raw.info["sfreq"]))
    mx = np.zeros(od.shape[1] - 1)
    out = []
    for ch in od:
        mx[:] = 0
        for lag in range(1, w + 1):
            mx[: len(ch) - lag] = np.maximum(mx[: len(ch) - lag], np.abs(ch[lag:] - ch[:-lag]))
        out.append(mx.copy())
    out = np.array(out)
    return dict(od_window_change_p9999=float(np.percentile(out, 99.99)), od_window_change_max=float(out.max()),
                od_threshold=5.0)


def regression_effect(subject, cfg, roi_mod, final_data, final_names):
    """ROI cross-correlation / PC1 share: MBLL output (before short-channel OLS) vs final ROI signals."""
    import mne
    mne.set_log_level("ERROR")
    f = STAGE_B / f"mbll/{subject}/{subject}_haemo_raw.fif"
    if not f.exists():
        return dict(regression_status="mbll haemo_raw.fif not found")
    raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR")
    if abs(raw.info["sfreq"] - SFREQ) > 1e-6:
        raw.resample(SFREQ, verbose="ERROR")
    try:
        means = roi_means(raw, roi_mod)
    except Exception as exc:  # noqa: BLE001  (reported, never silently skipped)
        return dict(regression_status=f"roi map failed: {exc}")
    names = [n for n in final_names if n in means]
    if len(names) < 3 or means[names[0]].shape[0] != final_data.shape[1]:
        return dict(regression_status=f"length/ROI mismatch (pre {means[names[0]].shape[0] if names else 'na'} vs final {final_data.shape[1]})")
    pre = np.vstack([means[n] for n in names])
    post = np.vstack([final_data[final_names.index(n)] for n in names])
    cut = int(60 * SFREQ)  # drop filter/edge transients for the summary
    pre, post = pre[:, cut:-cut], post[:, cut:-cut]
    return dict(regression_status="ok", pre_mean_abs_corr=mean_abs_corr(pre), post_mean_abs_corr=mean_abs_corr(post),
                pre_pc1_share=pc1_share(pre), post_pc1_share=pc1_share(post),
                pre_std_um=float(np.mean(pre.std(axis=1)) * 1e6), post_std_um=float(np.mean(post.std(axis=1)) * 1e6),
                diff_std_um=float(np.mean((post - pre).std(axis=1)) * 1e6))


def process_subject(subject):
    logging.disable(logging.CRITICAL)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    utils_te = _load("utils_te_audit", TE / "utils_te.py")
    seg_mod = _load("seg_audit", ROOT / "code/stage_d_granger/02_trial_segmentation.py")
    roi_mod = _load("roi_audit", ROOT / "code/stage_d_granger/01_extract_roi_signals.py")
    data, names, sfreq = utils_te.load_or_extract_roi_signals(subject, config=cfg)
    names = [str(n) for n in names]
    group = utils_te.get_subject_group(subject, config=cfg) if subject != "R10" else "excluded"
    raw = utils_te.load_preprocessed_fif(subject, config=cfg)
    segments = seg_mod.get_trial_segments(raw, config=cfg)
    size = int(cfg["stage_e_transfer_entropy"]["window"]["size_samples"])
    stride = int(cfg["stage_e_transfer_entropy"]["window"]["stride_samples"])
    wrows = window_rows(subject, group, names, data, segments, size, stride)

    rec = dict(subject=subject, group=group, n_samples=int(data.shape[1]), duration_s=data.shape[1] / SFREQ,
               n_trials=len(segments), roi_names=" ".join(names),
               in_trial_fraction=float(sum(b - a + 1 for a, b in segments) / data.shape[1]),
               samples_after_last_trial=int(data.shape[1] - 1 - segments[-1][1]))
    rec.update(roi_tail_zero_run=int(max(tail_zero_run(r) for r in data)),
               roi_longest_flat_run=int(max(longest_run(np.abs(np.diff(r)) < 1e-12 * max(abs(r).max(), 1e-30))
                                            for r in data)))
    # band power / bandwidth on the whole recording (mean over ROIs)
    bands = {"lt0p04": (0, 0.04), "b0p04_0p15": (0.04, 0.15), "b0p15_0p5": (0.15, 0.5), "gt0p5": (0.5, 12.5)}
    f, p = welch(data - data.mean(axis=1, keepdims=True), fs=SFREQ, nperseg=4096, axis=1)
    tot = p[:, 1:].sum(axis=1)
    for key, (lo, hi) in bands.items():
        sel = (f > lo) & (f <= hi) & (f > 0)
        rec[f"power_frac_{key}"] = float(np.mean(p[:, sel].sum(axis=1) / tot))
    rec["f95_signal_hz_recording"] = float(np.mean([f95(r) for r in data]))
    # cache vs re-extraction from the preprocessed FIF (ingestion check)
    re, rnames = roi_mod.extract_roi_signals(raw)
    rnames = [str(n) for n in rnames]
    if rnames == names and re.shape == data.shape:
        rec.update(cache_vs_fif_max_abs_diff=float(np.max(np.abs(re - data))),
                   cache_vs_fif_rel_diff=float(np.max(np.abs(re - data)) / np.max(np.abs(data))))
    else:
        rec.update(cache_vs_fif_max_abs_diff=np.nan, cache_vs_fif_note=f"shape/ROI mismatch {re.shape} {rnames} vs {data.shape} {names}")
    rec.update(stage_b_motion(subject))
    rec.update(od_change_percentiles(subject))
    rec.update(raw_intensity_checks(subject))
    rec.update(regression_effect(subject, cfg, roi_mod, data, names))
    return subject, wrows, rec


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    subs = a.subjects or (cfg["stage_e_transfer_entropy"]["subjects"]["Expert"]
                          + cfg["stage_e_transfer_entropy"]["subjects"]["Novice"])
    OUT.mkdir(parents=True, exist_ok=True)
    wrows, recs, t0 = [], [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(process_subject, s): s for s in subs}
        for fut in as_completed(futs):
            try:
                s, w, r = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"{futs[fut]}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            wrows += w
            recs.append(r)
            print(f"{s}: {len(w)} window-ROI rows ({time.perf_counter() - t0:.0f}s)", flush=True)
    if not a.subjects:  # excluded R10 as the positive control for the raw-intensity trailing-zero check
        recs.append(dict(subject="R10", group="excluded (positive control)", **raw_intensity_checks("R10"),
                         **stage_b_motion("R10")))
        subs = subs + ["R10"]
    order = {s: i for i, s in enumerate(subs)}
    wrows.sort(key=lambda r: (order[r["subject"]], r["trial"], r["window"], r["roi"]))
    recs.sort(key=lambda r: order[r["subject"]])
    write_csv(OUT / "window_features.csv", wrows)
    write_csv(OUT / "subject_recording_checks.csv", recs)
    reg = [{k: v for k, v in r.items() if k in ("subject", "group") or k.startswith(("pre_", "post_", "diff_", "regression_"))}
           for r in recs]
    write_csv(OUT / "stage_b_regression_effect.csv", reg)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
