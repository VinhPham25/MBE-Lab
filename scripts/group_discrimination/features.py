"""Load per-subject connectivity outputs from every method and turn them into feature matrices.

Every method writes the Stage D/E schema: `{trial}_connectivity` (20, n_windows) per trial, plus
`{trial}_ete_connectivity` for methods with a surrogate baseline. Connection order is
source-outer / target-inner over LPFC, CPFC, RPFC, LM1, SMA.

Window strategies (window count tracks task duration, so it must be controlled):
  all     mean over every window of the subject (unbalanced: Novices have 2-3x more windows)
  first   first window of each trial (2-5 windows per subject, not group-dependent)
  equal2  first window of trials 1 and 2 only (exactly 2 windows per subject)
"""
from __future__ import annotations

import csv
import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "outputs/stage_e_transfer_entropy/expert-novice"
REAL = E / "real_data_method3_vs_ng_free"
ROIS = ["LPFC", "CPFC", "RPFC", "LM1", "SMA"]
PAIRS = [(s, t) for s in range(5) for t in range(5) if s != t]
LABELS = [f"{ROIS[s]}-->{ROIS[t]}" for s, t in PAIRS]
STRATEGIES = ("all", "first", "equal2")
FEATURE_SETS = ("te20", "ai10", "strength")

# name -> (label, family, path template, {measure: (file template, key)})
METHODS = {
    "gc": ("Linear GC (Stage D)", "GC", {
        "raw": ("outputs/stage_d_granger/linear_gc/expert-novice/gc_connectivity/sub-{s}_gc_connectivity.npz",
                "connectivity")}),
    "p1_bivariate_dspte": ("Phase 1 bivariate dSPTE", "phase", {
        "raw": (E / "phase_1_bivariate_dspte/te_connectivity/sub-{s}_bivariate_dspte_connectivity.npz",
                "connectivity")}),
    "p2_multivariate_dspte": ("Phase 2 multivariate dSPTE", "phase", {
        "raw": (E / "phase_2_multivariate_dspte/te_connectivity/sub-{s}_multivariate_dspte_connectivity.npz",
                "connectivity"),
        "ete": (E / "phase_2_multivariate_dspte/ete_connectivity/sub-{s}_multivariate_ete_connectivity.npz",
                "ete_connectivity")}),
    "p3_bimodal_dspte": ("Phase 3 bimodal dSPTE", "phase", {
        "raw": (E / "phase_3_bimodal_dspte/te_connectivity/sub-{s}_bimodal_dspte_connectivity.npz",
                "connectivity")}),
    "p3_amplitude_branch": ("Phase 3 amplitude branch", "amplitude", {
        "raw": (E / "phase_3_bimodal_dspte/te_connectivity/sub-{s}_amplitude_branch_connectivity.npz",
                "connectivity")}),
    "p4_amplitude_dste": ("Phase 4 amplitude dSTE", "amplitude", {
        "raw": (E / "phase_4_amplitude_dste/te_connectivity/sub-{s}_amplitude_dste_connectivity.npz",
                "connectivity"),
        "ete": (E / "phase_4_amplitude_dste/ete_connectivity/sub-{s}_amplitude_ete_connectivity.npz",
                "ete_connectivity")}),
}
for _arm, _label in (("method3_ng", "Method 3 (NG)"), ("ng_free", "NG-free full"),
                     ("ng_free_cp2", "NG-free CP2"), ("ng_free_cp3", "NG-free CP3"),
                     ("ng_free_pca2", "NG-free PCA2"), ("ng_free_pca3", "NG-free PCA3")):
    METHODS[_arm] = (_label, "envelope", {
        "raw": (REAL / f"sub-{{s}}_{_arm}_connectivity.npz", "connectivity"),
        "ete": (REAL / f"sub-{{s}}_{_arm}_connectivity.npz", "ete_connectivity")})


CONFIG_PATH = ROOT / "config.yaml"
FIX = ROOT / "outputs/short_channel_fix"


def use_short_channel_fix_tree():
    """Point the loaders at outputs/short_channel_fix/ (Stage B short-channel fix re-run).

    Only methods that were re-run there are kept; unaffected subjects are symlinks to frozen files.
    """
    global CONFIG_PATH, BASELINE_CACHE
    fe = FIX / "stage_e_transfer_entropy/expert-novice"
    keep = {
        "gc": {"raw": (FIX / "stage_d_granger/linear_gc/expert-novice/gc_connectivity/sub-{s}_gc_connectivity.npz",
                       "connectivity")},
        "p4_amplitude_dste": {"raw": (fe / "phase_4_amplitude_dste/te_connectivity/sub-{s}_amplitude_dste_connectivity.npz",
                                      "connectivity")},
    }
    for arm in ("method3_ng", "ng_free", "ng_free_cp2"):
        keep[arm] = {"raw": (fe / f"real_data_method3_vs_ng_free/sub-{{s}}_{arm}_connectivity.npz", "connectivity"),
                     "ete": (fe / f"real_data_method3_vs_ng_free/sub-{{s}}_{arm}_connectivity.npz", "ete_connectivity")}
    for name in list(METHODS):
        if name not in keep:
            del METHODS[name]
        else:
            METHODS[name] = (METHODS[name][0], METHODS[name][1], keep[name])
    for name, measures in keep.items():
        if not any(Path(str(t).format(s="R3")).exists() for t, _ in measures.values()):
            METHODS.pop(name, None)
    CONFIG_PATH = FIX / "config_short_channel_fix.yaml"
    BASELINE_CACHE = FIX / "stage_e_transfer_entropy/expert-novice/group_discrimination/baseline_features.csv"


def subjects(config_path=None):
    config_path = config_path or CONFIG_PATH
    cfg = yaml.safe_load(Path(config_path).read_text())["stage_e_transfer_entropy"]["subjects"]
    return list(cfg["Expert"]), list(cfg["Novice"])


def _select(per_trial, strategy):
    """per_trial: list of (k, n_windows) arrays in trial order -> (k, n_selected) windows."""
    if strategy == "all":
        cols = per_trial
    elif strategy == "first":
        cols = [a[:, :1] for a in per_trial]
    elif strategy == "equal2":
        cols = [a[:, :1] for a in per_trial[:2]]
    else:
        raise ValueError(strategy)
    return np.concatenate(cols, axis=1) if cols else np.full((per_trial[0].shape[0], 0), np.nan)


def window_matrix(method, measure, subject, root=ROOT):
    """List of (20, n_windows) arrays per trial, in trial order; None if the subject has no file."""
    template, key = METHODS[method][2][measure]
    path = Path(str(template).format(s=subject))
    if not path.is_absolute():
        path = Path(root) / path
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    trials = [str(t) for t in d["trial_ids"]]
    trials.sort(key=lambda t: int(t.split("_")[-1]))
    out = []
    for t in trials:
        k = f"{t}_{key}"
        if k in d:
            a = np.asarray(d[k], float)
            out.append(np.where(np.isfinite(a), a, np.nan))
    return out or None


def subject_vector(method, measure, subject, strategy):
    per_trial = window_matrix(method, measure, subject)
    if per_trial is None:
        return None
    sel = _select(per_trial, strategy)
    with np.errstate(all="ignore"), _quiet():
        return np.nanmean(sel, axis=1) if sel.shape[1] else np.full(20, np.nan)


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def features_from_te20(V, feature_set):
    """V: (n, 20) directed vectors -> (n, p) features and names."""
    V = np.asarray(V, float)
    if feature_set == "te20":
        return V, list(LABELS)
    if feature_set == "ai10":
        cols, names = [], []
        for i in range(5):
            for j in range(i + 1, 5):
                cols.append(V[:, PAIRS.index((i, j))] - V[:, PAIRS.index((j, i))])
                names.append(f"AI {ROIS[i]}<->{ROIS[j]}")
        return np.column_stack(cols), names
    if feature_set == "strength":
        M = np.full((len(V), 5, 5), np.nan)
        for p, (s, t) in enumerate(PAIRS):
            M[:, s, t] = V[:, p]
        with np.errstate(all="ignore"), _quiet():
            out_s = np.nanmean(M, axis=2)
            in_s = np.nanmean(M, axis=1)
            glob = np.nanmean(V, axis=1, keepdims=True)
        names = [f"out {r}" for r in ROIS] + [f"in {r}" for r in ROIS] + ["global mean"]
        return np.column_stack([out_s, in_s, glob]), names
    raise ValueError(feature_set)


def method_matrix(method, measure, strategy, experts, novices):
    """(V (n, 20), y, subject ids) for subjects with a file and at least one finite value."""
    rows, y, ids = [], [], []
    for label, group in ((1, experts), (0, novices)):
        for s in group:
            v = subject_vector(method, measure, s, strategy)
            if v is None or not np.isfinite(v).any():
                continue
            rows.append(v)
            y.append(label)
            ids.append(s)
    return np.array(rows), np.array(y, int), ids


def window_rows(method, measure, experts, novices):
    """Window-level rows (all windows) for grouped cross-validation."""
    rows, y, groups = [], [], []
    for label, group in ((1, experts), (0, novices)):
        for s in group:
            per_trial = window_matrix(method, measure, s)
            if per_trial is None:
                continue
            W = np.concatenate(per_trial, axis=1).T
            W = W[np.isfinite(W).any(1)]
            rows.append(W)
            y += [label] * len(W)
            groups += [s] * len(W)
    return np.vstack(rows), np.array(y, int), np.array(groups)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASELINE_CACHE = ROOT / "outputs/stage_e_transfer_entropy/expert-novice/group_discrimination/baseline_features.csv"


def baseline_features(experts, novices, refresh=False):
    """Per subject x strategy: trial duration / window count and per-ROI HbO variance and envelope mean.

    Windows are cut exactly as the TE runners do (1351 samples, stride 1350, inside each trial).
    """
    if BASELINE_CACHE.exists() and not refresh:
        with BASELINE_CACHE.open() as f:
            return list(csv.DictReader(f))
    sys.path.insert(0, str(ROOT / "code"))
    sys.path.insert(0, str(ROOT / "code/stage_e_transfer_entropy"))
    utils_te = _load("utils_te_disc", ROOT / "code/stage_e_transfer_entropy/utils_te.py")
    seg_mod = _load("seg_disc", ROOT / "code/stage_d_granger/02_trial_segmentation.py")
    cfg = yaml.safe_load(Path(CONFIG_PATH).read_text())
    size = int(cfg["stage_e_transfer_entropy"]["window"]["size_samples"])
    stride = int(cfg["stage_e_transfer_entropy"]["window"]["stride_samples"])
    sfreq = 25.0
    logging.disable(logging.CRITICAL)
    rows = []
    for label, group in ((1, experts), (0, novices)):
        for s in group:
            data, roi_names, _ = utils_te.load_or_extract_roi_signals(s, config=cfg)
            raw = utils_te.load_preprocessed_fif(s, config=cfg)
            segments = seg_mod.get_trial_segments(raw, config=cfg)
            full = np.full((5, data.shape[1]), np.nan)
            for i, r in enumerate(roi_names):
                full[ROIS.index(str(r))] = data[i]
            per_trial, durations = [], []
            for onset, offset in segments:
                Yt = full[:, onset: offset + 1]
                durations.append(Yt.shape[1] / sfreq)
                wins = []
                for end in range(size, Yt.shape[1], stride):
                    w = Yt[:, end - size: end + 1]
                    with np.errstate(all="ignore"):
                        var = np.nanvar(w, axis=1)
                        env = np.array([np.abs(hilbert(x - x.mean())).mean() if np.isfinite(x).all()
                                        else np.nan for x in w])
                    wins.append(np.concatenate([var, env]))
                if wins:
                    per_trial.append(np.array(wins).T)
            for strategy in STRATEGIES:
                sel = _select(per_trial, strategy)
                with np.errstate(all="ignore"), _quiet():
                    stats = np.nanmean(sel, axis=1)
                row = dict(subject=s, label=label, strategy=strategy,
                           mean_trial_duration_s=float(np.mean(durations)),
                           total_windows=int(sum(a.shape[1] for a in per_trial)),
                           n_trials=len(segments))
                row.update({f"var {r}": float(v) for r, v in zip(ROIS, stats[:5])})
                row.update({f"envelope {r}": float(v) for r, v in zip(ROIS, stats[5:])})
                rows.append(row)
    BASELINE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with BASELINE_CACHE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return [{k: str(v) for k, v in r.items()} for r in rows]


def baseline_matrix(rows, strategy, kind, experts, novices):
    """kind: 'duration' (duration + window count) or 'signal' (HbO variance + envelope mean per ROI)."""
    cols = (["mean_trial_duration_s", "total_windows"] if kind == "duration"
            else [f"var {r}" for r in ROIS] + [f"envelope {r}" for r in ROIS])
    lookup = {(r["subject"], r["strategy"]): r for r in rows}
    X, y, ids = [], [], []
    for label, group in ((1, experts), (0, novices)):
        for s in group:
            r = lookup[(s, strategy)]
            X.append([float(r[c]) if r[c] not in ("", "nan") else np.nan for c in cols])
            y.append(label)
            ids.append(s)
    return np.array(X), np.array(y, int), ids, cols
