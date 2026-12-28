"""Run Method 3 (NG) and NG-free full continuous TE on real Expert-Novice ROI data.

Research runner, not production: production stays `conditional_te_v3`
(`phase_4/19_amplitude_ete.py`). Real-data inference here is EXPLORATORY: the
Method-3 fitted null is not calibrated on real recordings (see
data/simulated/te_continuous_joint_validation/FINDINGS.md).

Per window (1351 samples, same windowing as Phase 4):
  * training window = non-overlapping window from ANOTHER trial of the same
    subject (`independent_trial_window`), used to fit histories/NG/PCA/scales
  * all 20 directed pairs, learned histories, conditioned on the other 3 ROIs
  * Method 3 NG   : symbolic conditional TE, nonlinear-mean fitted-null draws
  * NG-free full  : KSG CMI (scalar-future target, full joint conditioning),
                    SAME fitted-null draws -> paired comparison

Output (per subject, per method; Stage D/E 20-vector schema):
  outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free/
    sub-{id}_method3_ng_connectivity.npz
    sub-{id}_ng_free_connectivity.npz
      Tr_N_connectivity / _ete_connectivity / _null_mean / _p_value /
      _valid_edge_mask : (20, n_windows)   [nats; NaN = unavailable]

Arms: --methods (default method3_ng ng_free). Extra arms come from scripts/cp_conditioner/ksg_arms.py:
  ng_free_cp2 / ng_free_cp3 (CP-compressed conditioners), ng_free_pca2 / ng_free_pca3 (controls).
  Every arm shares the same fitted-null draws; existing per-arm npz files are cached, not recomputed.

Extras: --coverage-only (why are estimates unavailable?), --shift-null SEED (calibration control).

Usage (from scripts/, single-threaded BLAS):
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../.venv/bin/python real_data_te/run_real_data_te.py --smoke
  ... real_data_te/run_real_data_te.py --subjects R7 R1 --draws 39
  ... real_data_te/run_real_data_te.py --workers 4            # all config subjects
  ... real_data_te/run_real_data_te.py --summarize            # group table from saved npz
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

ROOT = Path(__file__).resolve().parents[2]
TE = ROOT / "code/stage_e_transfer_entropy"
OUT = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/real_data_method3_vs_ng_free"
CANONICAL = ["LPFC", "CPFC", "RPFC", "LM1", "SMA"]
PAIRS = [(s, t) for s in range(5) for t in range(5) if s != t]  # source-outer, target-inner
LABELS = [f"{CANONICAL[s]}-->{CANONICAL[t]}" for s, t in PAIRS]
METHODS = {"method3_ng": "Method 3 (NG)", "ng_free": "NG-free full"}  # default arms (frozen run)
SCRIPTS = Path(__file__).resolve().parents[1]  # scripts/ (flat research modules + sibling packages)
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from cp_conditioner.ksg_arms import KSG_ARMS  # noqa: E402  (arm registry: PCA controls, CP, later Tucker)
ALL_METHODS = {**METHODS, **{a: s["label"] for a, s in KSG_ARMS.items() if a not in METHODS}}
KEYS = ("connectivity", "ete_connectivity", "null_mean", "p_value")
ALPHA = .05

sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(TE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stable_seed(subject, trial, win, src, tgt):
    base = sum(ord(c) * 31 ** i for i, c in enumerate(subject)) % 100003
    return 7_000_000 + base * 1000 + trial * 100 + win * 25 + src * 5 + tgt


def _nan_result():
    return {k: np.nan for k in KEYS}


def observed_symbolic(meta, src, tgt, u_max):
    """Raw NG conditional TE with no null (same call as simulated_pair's observed term)."""
    from conditional_te import lag_profiles
    lag = int(meta["history_lags"][src, tgt])
    v = lag_profiles(meta["symbol_seqs"][src], meta["symbol_seqs"][tgt],
                     meta["conditioner_symbols_per_pair"][src, tgt], meta["k0"], [lag],
                     "target", target_start=u_max)[0, 0]
    return float(v)


def _arm_key(arm):
    """Reason-key prefix: ng_free keeps its historical 'nf' so coverage tables stay compatible."""
    return "nf" if arm == "ng_free" else arm


def run_window(Y_win, training, cfg, p4, draws, subject, trial, win, valid_idx, coverage_only=False,
               methods=tuple(METHODS), pairs=None):
    """Return ({method: {pair_index: {key: float}}}, info). info records WHY anything is unavailable.

    `methods` selects arms (Method 3 and/or KSG arms from `ksg_arms.KSG_ARMS`). Every arm sees the
    SAME fitted-null draws (regenerated deterministically from `_stable_seed`).
    `pairs`: optional set of canonical (source, target) pairs to compute; others are skipped.
    draws=0 computes observed statistics only (no null, p-values NaN).
    """
    from continuous_joint_te import pair_inputs, prepare_continuous
    from cp_conditioner.cp_continuous_te import cp_settings
    from diagnose_joint_envelope_te import prepare
    from cp_conditioner.ksg_arms import ksg_arm_inference
    from nonlinear_mean_te import _simulate_fit, fit_nonlinear_mean
    from validate_continuous_joint_te import symbolic_inference

    Y, X = Y_win, training  # rows already restricted to valid ROIs; valid_idx = canonical ids
    continuous = prepare_continuous(Y, X, cfg, p4, native=False)
    meta, _, _ = prepare("real", X, Y, cfg, p4)  # fits NG + histories on training only
    u_max = continuous["u_max"]
    settings = cp_settings(cfg)
    want_m3 = "method3_ng" in methods
    arms = [m for m in methods if m in KSG_ARMS]
    out = {m: {} for m in methods}
    info = {"_window": {"theiler": int(continuous["theiler"]), "tau": int(continuous["tau"]),
                        "span": int(continuous["span"])}}
    for local_s, s in enumerate(valid_idx):
        for local_t, t in enumerate(valid_idx):
            if s == t or (pairs is not None and (s, t) not in pairs):
                continue
            pi = PAIRS.index((s, t))
            res = {m: _nan_result() for m in methods}
            why, diag = {}, {}
            seed = _stable_seed(subject, trial, win, s, t)
            pair = None
            if want_m3:
                try:  # observed statistics never depend on the null model
                    res["method3_ng"]["connectivity"] = observed_symbolic(meta, local_s, local_t, u_max)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    why["m3_observed"] = str(exc)
            if arms:
                try:
                    pair = pair_inputs(continuous, local_s, local_t, lags=meta["history_lags"])
                    info["_window"]["aligned_rows"] = int(len(pair["times"]))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    for arm in arms:
                        why[f"{_arm_key(arm)}_observed"] = str(exc)
            fit, nulls = None, None
            try:
                if draws > 0 or coverage_only:
                    fit = fit_nonlinear_mean(meta, X, local_s, local_t, u_max)
            except (ValueError, np.linalg.LinAlgError) as exc:
                why["fit"] = str(exc)
            if fit is not None and not coverage_only:
                try:
                    nulls = _simulate_fit(meta, fit, local_t, draws, seed)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    why["simulate"] = str(exc)
            if want_m3 and nulls is not None:
                sym = symbolic_inference(meta, local_s, local_t, nulls, u_max)
                if sym.get("available"):
                    res["method3_ng"].update(connectivity=sym["raw_te"], ete_connectivity=sym["ete"],
                                             null_mean=sym["null_mean"], p_value=sym["p_value"])
                else:
                    why["m3_null"] = sym.get("invalid_reason", "unavailable")
            ok = {}
            for arm in arms:
                key = _arm_key(arm)
                ok[arm] = False
                if pair is None:
                    continue
                logs = {"method3_fitted": nulls} if nulls is not None else {}
                cont = ksg_arm_inference(arm, continuous, pair, meta["history_lags"], logs,
                                         scalar_future=True, seed=seed, settings=settings)
                if "cp" in cont:
                    diag[arm] = cont["cp"]
                if not cont["available"]:
                    why[f"{key}_observed"] = cont.get("invalid_reason", "unavailable")
                    continue
                observed = cont["observed"]["cmi_nats"]
                res[arm]["connectivity"] = observed
                ok[arm] = True
                if nulls is not None:
                    null = cont["nulls"].get("method3_fitted", {})
                    if null.get("available"):
                        res[arm] = dict(connectivity=observed, ete_connectivity=observed - null["mean_nats"],
                                        null_mean=null["mean_nats"], p_value=null["p_value"])
                    else:
                        why[f"{key}_null"] = null.get("invalid_reason", "unavailable")
            for m in methods:
                out[m][pi] = res[m]
            row = dict(fit_ok=fit is not None,
                       m3_obs_ok=bool(np.isfinite(res["method3_ng"]["connectivity"])) if want_m3 else None,
                       nf_obs_ok=ok.get("ng_free"))
            row.update({f"{arm}_obs_ok": v for arm, v in ok.items() if arm != "ng_free"})
            if diag:
                row["cp_diagnostics"] = diag
            info[LABELS[pi]] = {**row, **why}
    return out, info


def process_subject(subject, cfg_path, draws, max_windows, trials_only, overwrite,
                    out_dir=OUT, shift_seed=None, coverage_only=False, methods=tuple(METHODS)):
    logging.disable(logging.CRITICAL)
    out_dir = Path(out_dir)
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    outputs = {m: out_dir / f"sub-{subject}_{m}_connectivity.npz" for m in methods}
    if (not overwrite and max_windows is None and not trials_only and not coverage_only):
        methods = tuple(m for m in methods if not outputs[m].exists())  # per-arm caching
        outputs = {m: outputs[m] for m in methods}
        if not methods:
            return subject, "cached", 0, {}
    utils_te = _load("utils_te_real", TE / "utils_te.py")
    seg_mod = _load("seg_real", ROOT / "code/stage_d_granger/02_trial_segmentation.py")
    from joint_history_te import independent_trial_window
    from evaluate_envelope_refinement import get_p4
    from cp_conditioner.cp_continuous_te import cp_settings
    p4 = get_p4()
    logging.disable(logging.CRITICAL)

    data, roi_names, _ = utils_te.load_or_extract_roi_signals(subject, config=cfg)
    roi_names = [str(r) for r in roi_names]
    raw = utils_te.load_preprocessed_fif(subject, config=cfg)
    segments = seg_mod.get_trial_segments(raw, config=cfg)
    # Cached ROI arrays may already omit bad ROIs (R11: 3 rows); roi_names gives canonical identity.
    keep = [i for i in range(len(data)) if np.isfinite(data[i]).all()]
    data, roi_names = data[keep], [roi_names[i] for i in keep]
    valid_idx = [CANONICAL.index(n) for n in roi_names]
    if len(valid_idx) < 3:
        raise ValueError(f"{subject}: fewer than 3 valid ROIs ({valid_idx})")
    if shift_seed is not None:
        # Calibration control: independent circular shift per ROI keeps each ROI's own
        # autocorrelation/spectrum but destroys every cross-ROI relationship.
        rng = np.random.default_rng([shift_seed, _stable_seed(subject, 0, 0, 0, 0)])
        n = data.shape[1]
        data = np.stack([np.roll(row, int(rng.integers(int(.1 * n), int(.9 * n)))) for row in data])
    size = int(cfg["stage_e_transfer_entropy"]["window"]["size_samples"])
    stride = int(cfg["stage_e_transfer_entropy"]["window"]["stride_samples"])
    group = utils_te.get_subject_group(subject, config=cfg)

    per_trial, skipped, cover_rows = {}, {}, []
    t0 = time.perf_counter()
    for k, (onset, offset) in enumerate(segments):
        trial_id = f"Tr_{k + 1}"
        if trials_only and (k + 1) not in trials_only:
            continue
        Yt = data[:, onset: offset + 1]
        if Yt.shape[1] < size + 1:
            skipped[trial_id] = "trial shorter than window"
            continue
        training, train_id = independent_trial_window(data, segments, k, size + 1)
        if training is None:
            skipped[trial_id] = "no independent training window in another trial"
            continue
        wins = []
        for w, end in enumerate(range(size, Yt.shape[1], stride), 1):
            if max_windows is not None and w > max_windows:
                break
            res, info = run_window(Yt[:, end - size: end + 1], training, cfg, p4, draws,
                                   subject, k + 1, w, valid_idx, coverage_only, methods)
            wins.append((res, info, train_id))
            if coverage_only:
                for label, v in info.items():
                    if label.startswith("_"):
                        continue
                    cover_rows.append(dict(subject=subject, group=group, trial=trial_id, window=w,
                                           connection=label, target=label.split("-->")[1],
                                           **info["_window"], **v))
        per_trial[trial_id] = wins

    if coverage_only:
        return subject, "coverage", sum(len(v) for v in per_trial.values()), cover_rows
    if trials_only or (max_windows is not None and shift_seed is None):
        return subject, "partial (not saved)", sum(len(v) for v in per_trial.values()), per_trial

    out_dir.mkdir(parents=True, exist_ok=True)
    for method, path in outputs.items():
        save = {}
        for trial_id, wins in per_trial.items():
            for key in KEYS:
                arr = np.full((20, len(wins)), np.nan)
                for j, (res, _, _) in enumerate(wins):
                    for pi, vals in res[method].items():
                        arr[pi, j] = vals[key]
                save[f"{trial_id}_{key}"] = arr
            save[f"{trial_id}_valid_edge_mask"] = np.isfinite(save[f"{trial_id}_p_value"])
            save[f"{trial_id}_notes_json"] = np.array(json.dumps(
                [dict(training_trial=tid, **info) for _, info, tid in wins]))
        save.update(subject_id=np.array(subject), group=np.array(group),
                    trial_ids=np.array(list(per_trial)),
                    window_counts=np.array([len(v) for v in per_trial.values()]),
                    roi_names_used=np.array(roi_names),
                    connection_labels=np.array(LABELS), n_trials=np.array(len(per_trial)),
                    params_json=np.array(json.dumps({
                        "method": method, "label": ALL_METHODS[method], "draws": draws,
                        "alpha": ALPHA, "null": "method3_fitted",
                        "cp_conditioner": (cp_settings(cfg) if method.startswith("ng_free_cp") else None),
                        "scope": "exploratory real-data run; null not calibrated on real recordings",
                        "shift_null_seed": shift_seed, "max_windows_per_trial": max_windows,
                        "skipped_trials": skipped, "elapsed_s": round(time.perf_counter() - t0, 1)})))
        np.savez(path, **save)
    return subject, "ok", sum(len(v) for v in per_trial.values()), {}


def write_coverage(rows, methods=tuple(METHODS), out_dir=OUT):
    """Long per-pair table plus per-subject / per-target-ROI / per-group summaries of unavailable estimates.

    Default arms keep the legacy `coverage_*.csv` names; any other arm set writes `coverage_cp_*.csv`
    so the frozen Method 3 / NG-free tables are never overwritten.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    legacy = set(methods) <= set(METHODS)
    pre = "coverage" if legacy else "coverage_cp"
    new_arms = [m for m in methods if m in KSG_ARMS and m not in METHODS]
    flags = {"m3_obs_ok": "frac_m3_observed_ok", "nf_obs_ok": "frac_ng_free_observed_ok",
             **{f"{a}_obs_ok": f"frac_{a}_observed_ok" for a in new_arms}}
    cols = (["subject", "group", "trial", "window", "connection", "target", "theiler", "tau", "span",
             "aligned_rows", "fit_ok", *flags, "fit", "m3_observed", "nf_observed"]
            + [f"{a}_observed" for a in new_arms])
    with (out_dir / f"{pre}_pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    def frac(rs, key):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else ""

    def agg(keyf, name):
        groups = {}
        for r in rows:
            groups.setdefault(keyf(r), []).append(r)
        out = []
        for k, rs in sorted(groups.items()):
            row = {name: k, "n_pairs": len(rs), "frac_null_fit_ok": frac(rs, "fit_ok")}
            row.update({col: frac(rs, key) for key, col in flags.items()
                        if any(r.get(key) is not None for r in rows)})
            row.update(theiler_samples=rs[0]["theiler"] if name == "subject" else "",
                       median_aligned_rows=float(np.median([r["aligned_rows"] for r in rs
                                                            if "aligned_rows" in r] or [np.nan])))
            out.append(row)
        return out

    for keyf, name, fname in ((lambda r: f"{r['group']}:{r['subject']}", "subject", f"{pre}_by_subject.csv"),
                              (lambda r: f"{r['group']}:{r['target']}", "group_target_roi", f"{pre}_by_target_roi.csv"),
                              (lambda r: r["group"], "group", f"{pre}_by_group.csv")):
        table = agg(keyf, name)
        with (out_dir / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader(); w.writerows(table)
    print(f"wrote coverage tables to {out_dir}")
    show = [col for col in flags.values() if any(col in t for t in agg(lambda r: r["group"], "group"))]
    for t in agg(lambda r: r["group"], "group") + agg(lambda r: f"{r['group']}:{r['subject']}", "subject"):
        label = t.get("group") or t.get("subject")
        cells = "  ".join(f"{c.replace('frac_', '').replace('_observed_ok', '')} {float(t[c]):.2f}"
                          for c in show if t.get(c) not in (None, ""))
        print(f"  {label:12s} null-fit {float(t['frac_null_fit_ok']):.2f}  {cells}  theiler {t['theiler_samples']}")


def summarize(directory=OUT):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    groups = {g: cfg["stage_e_transfer_entropy"]["subjects"][g] for g in ("Expert", "Novice")}
    rows = []
    present = {m: n for m, n in ALL_METHODS.items()
               if any((directory / f"sub-{s}_{m}_connectivity.npz").exists() for g in groups.values() for s in g)}
    for method, name in present.items():
        for pi, label in enumerate(LABELS):
            row = {"method": method, "connection": label}
            for g, subs in groups.items():
                te, flags, n, tot = [], 0, 0, 0
                for s in subs:
                    path = directory / f"sub-{s}_{method}_connectivity.npz"
                    if not path.exists():
                        continue
                    d = np.load(path, allow_pickle=True)
                    for tid in d["trial_ids"]:
                        p, v = d[f"{tid}_p_value"][pi], d[f"{tid}_connectivity"][pi]
                        ok = np.isfinite(p)
                        fin = np.isfinite(v)
                        te += list(v[fin]); tot += len(v)
                        flags += int(np.sum(p[ok] <= ALPHA)); n += int(ok.sum())
                row.update({f"{g}_mean_te": float(np.mean(te)) if te else np.nan,
                            f"{g}_flag_rate": flags / n if n else np.nan,
                            f"{g}_null_valid_frac": n / tot if tot else np.nan,
                            f"{g}_n_windows_with_null": n})
            row["Expert_minus_Novice_te"] = row["Expert_mean_te"] - row["Novice_mean_te"]
            rows.append(row)
    path = directory / "summary_by_group.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for method in present:
        r = [x for x in rows if x["method"] == method]
        print(f"{ALL_METHODS[method]}: mean flag rate Expert={np.nanmean([x['Expert_flag_rate'] for x in r]):.3f} "
              f"Novice={np.nanmean([x['Novice_flag_rate'] for x in r]):.3f}; "
              f"null valid Expert={np.nanmean([x['Expert_null_valid_frac'] for x in r]):.2f} "
              f"Novice={np.nanmean([x['Novice_null_valid_frac'] for x in r]):.2f}; "
              f"Expert>Novice TE on {sum(x['Expert_minus_Novice_te'] > 0 for x in r)}/20 connections")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+")
    ap.add_argument("--draws", type=int, default=39, help="fitted-null draws per pair (default 39, as in validation)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--trials", type=int, nargs="+", help="debug: only these 1-based trials (nothing saved)")
    ap.add_argument("--max-windows", type=int, help="debug: windows per trial (nothing saved)")
    ap.add_argument("--smoke", action="store_true", help="1 subject, 1 trial, 1 window, 7 draws; nothing saved")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--shift-null", type=int, metavar="SEED",
                    help="calibration control: circularly shift each ROI independently (keeps own "
                         "autocorrelation, destroys cross-ROI links); saves to <out>/shifted_null/seed_N/")
    ap.add_argument("--methods", nargs="+", choices=list(ALL_METHODS), default=list(METHODS),
                    help="arms to run (default: the two frozen arms). Existing per-arm outputs are "
                         "cached and skipped; e.g. --methods ng_free_cp2 ng_free_cp3 [ng_free_pca2 ng_free_pca3]")
    ap.add_argument("--coverage-only", action="store_true",
                    help="no nulls: log per-pair WHY estimates are unavailable (fast); writes coverage_*.csv")
    a = ap.parse_args()
    out_dir = OUT / "shifted_null" / f"seed_{a.shift_null}" if a.shift_null is not None else OUT
    if a.summarize:
        return summarize(out_dir)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    subs = a.subjects or (cfg["stage_e_transfer_entropy"]["subjects"]["Expert"]
                          + cfg["stage_e_transfer_entropy"]["subjects"]["Novice"])
    trials, maxw, draws = a.trials, a.max_windows, a.draws
    if a.smoke:
        subs, trials, maxw, draws = subs[:1], [1], 1, 7
    cfg_path = str(ROOT / "config.yaml")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(process_subject, s, cfg_path, draws, maxw, trials, a.overwrite,
                               out_dir, a.shift_null, a.coverage_only, tuple(a.methods)): s for s in subs}
        cover_rows = []
        for fut in as_completed(futures):
            s = futures[fut]
            try:
                subject, status, n, extra = fut.result()
            except Exception as exc:  # per-subject isolation
                print(f"{s}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            print(f"{subject}: {status}, {n} windows ({time.perf_counter() - t0:.0f}s elapsed)", flush=True)
            if a.coverage_only:
                cover_rows += extra
            if isinstance(extra, dict) and extra:
                for tid, wins in extra.items():
                    for res, info, _ in wins:
                        for m in res:
                            p = np.array([res[m][i]["p_value"] for i in res[m]])
                            te = np.array([res[m][i]["connectivity"] for i in res[m]])
                            print(f"  {tid} {ALL_METHODS[m]:24s} valid {int(np.isfinite(p).sum())}/{len(p)}  "
                                  f"mean TE {np.nanmean(te):.4f}  flagged {int(np.sum(p <= ALPHA))}")
                        for k, v in list(info.items())[:5]:
                            print(f"    note {k}: {v}")
    if a.coverage_only and cover_rows:
        write_coverage(cover_rows, tuple(a.methods))


if __name__ == "__main__":
    main()
