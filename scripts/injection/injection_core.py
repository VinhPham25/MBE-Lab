"""Semi-synthetic injection on real preprocessed ROI signals (research only).

Question: can the Stage E estimators see a KNOWN directed coupling when it is planted in real HbO
recordings (real noise, real autocorrelation, real shared physiology, real motion residue)?

Injection (whole recording, so independent training windows contain it too):
    Y'(t) = Y(t) + g * (X(t - lag) - mean(X)),    g = strength * std(Y) / std(X)
`strength` = std of the injected component / std of the original target ROI signal.
strength 0 is the identity: results must equal the existing real-data run bit for bit.

Only the target ROI is modified. The source and the other ROIs are untouched, so the injected
edge X->Y is the only planted dependence. Each (injected pair, strength) is a separate variant
(never several injections at once: that would create chains / common drivers).

Evaluated per window (first window of each trial, as in the shifted-control runs): the injected
pair (forward) and its reverse pair (specificity). Arms, windowing, independent-training-window
rule, 39 fitted-null draws and per-pair seeds are the same as `real_data_te/run_real_data_te.py`
(same `_stable_seed`), so strength 0 reproduces the saved npz exactly.

Nothing here modifies the flat research chain or production code. Unavailable estimates stay NaN
with a recorded reason, never 0.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from real_data_te.run_real_data_te import (  # noqa: E402  (also puts code/ and TE on sys.path)
    CANONICAL, KSG_ARMS, ROOT, TE, _arm_key, _nan_result, _stable_seed, observed_symbolic)

DEFAULT_ARMS = ("method3_ng", "ng_free", "ng_free_cp2")
# Fixed injected pairs (by ROI name). Chosen to (a) exist for as many subjects as possible and
# (b) cover prefrontal->prefrontal with RPFC as target (RPFC is the target most hit by unstable
# fitted nulls), prefrontal->M1 and M1->prefrontal. R11 has only LPFC/CPFC/RPFC; R2 has no SMA.
DEFAULT_INJECT_PAIRS = (("LPFC", "RPFC"), ("CPFC", "LM1"), ("LM1", "LPFC"))
DEFAULT_STRENGTHS = (0.25, 0.5, 1.0, 2.0)  # strength 0 (identity) is always evaluated as baseline
DEFAULT_LAG = 50  # samples = 2 s at 25 Hz
EVAL_ROLES = ("forward", "reverse")


def inject_lagged_copy(data, src, tgt, strength, lag):
    """Return a copy of data (n_roi, T) with a lagged copy of ROI `src` added into ROI `tgt`.

    The first `lag` samples of the delayed source repeat the source's first value (mean-removed);
    this never reaches a TE window because trials start long after the recording start.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or src == tgt or not (0 <= src < len(data) and 0 <= tgt < len(data)):
        raise ValueError("Distinct valid source/target rows of a 2-D ROI matrix required")
    if strength < 0 or lag < 1 or lag >= data.shape[1]:
        raise ValueError("strength >= 0 and 1 <= lag < T required")
    out = data.copy()
    if strength == 0:
        return out
    x = data[src] - data[src].mean()
    sx, sy = float(x.std()), float(data[tgt].std())
    if sx <= 0 or sy <= 0:
        raise ValueError("Constant source or target ROI cannot carry an injection")
    delayed = np.concatenate([np.full(lag, x[0]), x[:-lag]])
    out[tgt] = data[tgt] + strength * (sy / sx) * delayed
    return out


def injected_variance_fraction(data, src, tgt, strength, lag):
    """Share of the injected target's variance that comes from the planted component."""
    inj = inject_lagged_copy(data, src, tgt, strength, lag)
    comp = inj[tgt] - data[tgt]
    return float(comp.var() / inj[tgt].var()) if inj[tgt].var() > 0 else float("nan")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_subject(subject, cfg, shift_seed=None):
    """Same loading/segmentation/shift code path as `real_data_te.run_real_data_te.process_subject`."""
    logging.disable(logging.CRITICAL)
    utils_te = _load("utils_te_inj", TE / "utils_te.py")
    seg_mod = _load("seg_inj", ROOT / "code/stage_d_granger/02_trial_segmentation.py")
    data, roi_names, _ = utils_te.load_or_extract_roi_signals(subject, config=cfg)
    roi_names = [str(r) for r in roi_names]
    raw = utils_te.load_preprocessed_fif(subject, config=cfg)
    segments = seg_mod.get_trial_segments(raw, config=cfg)
    keep = [i for i in range(len(data)) if np.isfinite(data[i]).all()]
    data, roi_names = data[keep], [roi_names[i] for i in keep]
    valid_idx = [CANONICAL.index(n) for n in roi_names]
    if len(valid_idx) < 3:
        raise ValueError(f"{subject}: fewer than 3 valid ROIs ({valid_idx})")
    if shift_seed is not None:
        rng = np.random.default_rng([shift_seed, _stable_seed(subject, 0, 0, 0, 0)])
        n = data.shape[1]
        data = np.stack([np.roll(row, int(rng.integers(int(.1 * n), int(.9 * n)))) for row in data])
    group = utils_te.get_subject_group(subject, config=cfg)
    return dict(data=data, roi_names=roi_names, valid_idx=valid_idx, segments=segments, group=group)


def run_window_pairs(Y_win, training, cfg, p4, draws, subject, trial, win, valid_idx, eval_pairs,
                     methods=DEFAULT_ARMS):
    """Same computation as `run_real_data_te.run_window` but only for `eval_pairs` (canonical ids).

    Returns {(s, t): {arm: {key: float}, '_why': {...}}} with `s, t` canonical ROI ids.
    """
    from continuous_joint_te import pair_inputs, prepare_continuous
    from cp_conditioner.cp_continuous_te import cp_settings
    from cp_conditioner.ksg_arms import ksg_arm_inference
    from diagnose_joint_envelope_te import prepare
    from nonlinear_mean_te import _simulate_fit, fit_nonlinear_mean
    from validate_continuous_joint_te import symbolic_inference

    continuous = prepare_continuous(Y_win, training, cfg, p4, native=False)
    meta, _, _ = prepare("real", training, Y_win, cfg, p4)
    u_max = continuous["u_max"]
    settings = cp_settings(cfg)
    want_m3 = "method3_ng" in methods
    arms = [m for m in methods if m in KSG_ARMS]
    local = {c: i for i, c in enumerate(valid_idx)}
    out = {}
    for s, t in eval_pairs:
        res = {m: _nan_result() for m in methods}
        why = {}
        if s not in local or t not in local:
            for m in methods:
                why[m] = "roi_not_available_for_subject"
            out[(s, t)] = dict(res, _why=why)
            continue
        ls, lt = local[s], local[t]
        seed = _stable_seed(subject, trial, win, s, t)
        if want_m3:
            try:
                res["method3_ng"]["connectivity"] = observed_symbolic(meta, ls, lt, u_max)
            except (ValueError, np.linalg.LinAlgError) as exc:
                why["method3_ng"] = f"observed: {exc}"
        pair = None
        if arms:
            try:
                pair = pair_inputs(continuous, ls, lt, lags=meta["history_lags"])
            except (ValueError, np.linalg.LinAlgError) as exc:
                for arm in arms:
                    why[arm] = f"observed: {exc}"
        fit = nulls = None
        try:
            fit = fit_nonlinear_mean(meta, training, ls, lt, u_max)
        except (ValueError, np.linalg.LinAlgError) as exc:
            for m in methods:
                why.setdefault(m, f"null_fit: {exc}")
            why["_null"] = f"null_fit: {exc}"
        if fit is not None:
            try:
                nulls = _simulate_fit(meta, fit, lt, draws, seed)
            except (ValueError, np.linalg.LinAlgError) as exc:
                why["_null"] = f"simulate: {exc}"
                for m in methods:
                    why.setdefault(m, f"null_simulate: {exc}")
        if want_m3 and nulls is not None:
            sym = symbolic_inference(meta, ls, lt, nulls, u_max)
            if sym.get("available"):
                res["method3_ng"].update(connectivity=sym["raw_te"], ete_connectivity=sym["ete"],
                                         null_mean=sym["null_mean"], p_value=sym["p_value"])
            else:
                why["method3_ng"] = f"null: {sym.get('invalid_reason', 'unavailable')}"
        for arm in arms:
            if pair is None:
                continue
            logs = {"method3_fitted": nulls} if nulls is not None else {}
            cont = ksg_arm_inference(arm, continuous, pair, meta["history_lags"], logs,
                                     scalar_future=True, seed=seed, settings=settings)
            if not cont["available"]:
                why[arm] = f"observed: {cont.get('invalid_reason', 'unavailable')}"
                continue
            observed = cont["observed"]["cmi_nats"]
            res[arm]["connectivity"] = observed
            if nulls is not None:
                null = cont["nulls"].get("method3_fitted", {})
                if null.get("available"):
                    res[arm] = dict(connectivity=observed, ete_connectivity=observed - null["mean_nats"],
                                    null_mean=null["mean_nats"], p_value=null["p_value"])
                else:
                    why[arm] = f"null: {null.get('invalid_reason', 'unavailable')}"
        out[(s, t)] = dict(res, _why=why)
    return out


def variant_records(subject, cfg, p4, base, strength, inject_pair, lag, draws, methods, eval_pairs,
                    shift_seed=None, max_trials=None):
    """All records for one (subject, base, injected pair, strength) variant.

    inject_pair None (or strength 0) = no injection (baseline). `eval_pairs` is a list of
    (canonical src, canonical tgt, role) triples evaluated for every first window.
    """
    from joint_history_te import independent_trial_window

    sub = load_subject(subject, cfg, shift_seed)
    data, valid_idx, segments = sub["data"], sub["valid_idx"], sub["segments"]
    local = {c: i for i, c in enumerate(valid_idx)}
    size = int(cfg["stage_e_transfer_entropy"]["window"]["size_samples"])
    inj_info = dict(inj_src="", inj_tgt="", injected_var_fraction=np.nan, inj_status="none")
    if inject_pair is not None and strength > 0:
        s, t = inject_pair
        inj_info.update(inj_src=CANONICAL[s], inj_tgt=CANONICAL[t])
        if s in local and t in local:
            data = inject_lagged_copy(data, local[s], local[t], strength, lag)
            inj_info.update(inj_status="ok",
                            injected_var_fraction=injected_variance_fraction(
                                sub["data"], local[s], local[t], strength, lag))
        else:
            inj_info.update(inj_status="roi_not_available_for_subject")
    rows = []
    for k, (onset, offset) in enumerate(segments):
        if max_trials is not None and k >= max_trials:
            break
        trial = k + 1
        Yt = data[:, onset: offset + 1]
        base_row = dict(subject=subject, group=sub["group"], base=base, strength=strength, lag=lag,
                        trial=f"Tr_{trial}", window=1, **inj_info)
        if Yt.shape[1] < size + 1:
            rows.append(dict(base_row, role="", arm="", reason="trial shorter than window"))
            continue
        training, train_id = independent_trial_window(data, segments, k, size + 1)
        if training is None:
            rows.append(dict(base_row, role="", arm="", reason="no independent training window in another trial"))
            continue
        pairs = [(s, t) for s, t, _ in eval_pairs]
        if inj_info["inj_status"] not in ("ok", "none"):
            for s, t, role in eval_pairs:
                for arm in methods:
                    rows.append(dict(base_row, role=role, eval_src=CANONICAL[s], eval_tgt=CANONICAL[t],
                                     arm=arm, reason=inj_info["inj_status"]))
            continue
        res = run_window_pairs(Yt[:, : size + 1], training, cfg, p4, draws, subject, trial, 1,
                               valid_idx, pairs, methods)
        for s, t, role in eval_pairs:
            r = res[(s, t)]
            for arm in methods:
                v = r[arm]
                reason = r["_why"].get(arm, "")
                if not np.isfinite(v["p_value"]) and not reason:
                    reason = r["_why"].get("_null", "unavailable")
                rows.append(dict(base_row, role=role, eval_src=CANONICAL[s], eval_tgt=CANONICAL[t], arm=arm,
                                 raw_te=v["connectivity"], ete=v["ete_connectivity"],
                                 null_mean=v["null_mean"], p_value=v["p_value"], reason=reason,
                                 training_trial=train_id))
    return rows
