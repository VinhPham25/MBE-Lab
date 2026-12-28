"""Adapters for the five existing estimators; no production config mutation."""
from __future__ import annotations

from copy import deepcopy
import logging

import numpy as np

from task_progress.normalization import REFERENCE_INTERVALS, REFERENCE_SECONDS, TARGET_POINTS

METHODS = ("gc", "phase4", "method3_ng", "ng_free", "ng_free_cp2")
ROIS = ("LPFC", "CPFC", "RPFC", "LM1", "SMA")
PAIRS = [(s, t) for s in range(5) for t in range(5) if s != t]
ARMS = ("normalized", "matched_seconds")


def settings_for(base_config, arm, target_points=TARGET_POINTS):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = deepcopy(base_config)
    signal = cfg["stage_e_transfer_entropy"]["signal"]
    ratio = target_points / REFERENCE_INTERVALS if arm == "normalized" else 1.0
    convert = lambda n: max(1, int(np.floor(n * ratio + 0.5)))
    signal["u_max"] = convert(int(signal.get("u_max", 300)))
    signal["history_ar_max_order"] = convert(8)
    signal["temporal_exclusion_min_samples"] = convert(25)
    cp = cfg["stage_e_transfer_entropy"].setdefault("cp_conditioner", {})
    cp["lag_step_max"] = convert(int(cp.get("lag_step_max", 50)))
    if isinstance(cp.get("lag_step"), int):
        cp["lag_step"] = convert(cp["lag_step"])
    # Both P4 and Method 3 must fit histories and quantizers on the other trial.
    cfg["stage_e_transfer_entropy"]["phase_4"].setdefault("history_alignment", {})["enabled"] = True
    order = int(cfg["stage_d_granger"]["linear_gc"]["var"]["order"])
    scale = REFERENCE_SECONDS if arm == "normalized" else 1.0
    spec = dict(
        arm=arm, time_unit="trial" if arm == "normalized" else "second",
        sample_rate=target_points if arm == "normalized" else 25.0,
        gc_order=convert(order), gc_band=[0.01 * scale, 0.07 * scale],
        gc_frequency_grid=(np.arange(11) * 0.01 * scale).tolist(),
        u_max=signal["u_max"], history_ar_max_order=signal["history_ar_max_order"],
        temporal_exclusion_min_samples=signal["temporal_exclusion_min_samples"],
        cp_lag_step_max=cp["lag_step_max"],
    )
    return cfg, spec


def estimate_trial(evaluation, training, names, base_config, arm, *, seed=0, methods=METHODS):
    """Observed features only; each method failure is explicit and isolated.

    Phase 4 and Method 3 share the history-aligned NG fit. Phase 4 retains
    the existing full-profile support check; Method 3 evaluates the selected
    training lag. They can coincide and are not independent confirmations.
    """
    from real_data_te.run_real_data_te import observed_symbolic
    from evaluate_envelope_refinement import get_p4
    from simulation.baselines import _gc_module
    from continuous_joint_te import pair_inputs, prepare_continuous
    from cp_conditioner.cp_continuous_te import cp_settings
    from cp_conditioner.ksg_arms import ksg_arm_inference

    logging.disable(logging.CRITICAL)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    ev, tr = np.asarray(evaluation, float), np.asarray(training, float)
    if ev.ndim != 2 or ev.shape != tr.shape or len(names) != len(ev):
        raise ValueError("Matching ROI rows and equal-length independent trials required")
    if np.shares_memory(ev, tr) or np.array_equal(ev, tr, equal_nan=True):
        raise ValueError("Estimator training must use the other trial")
    if len(set(names)) != len(names) or not set(names).issubset(ROIS):
        raise ValueError("Unexpected ROI names")
    if not np.isfinite(ev).all() or not np.isfinite(tr).all():
        raise ValueError("Pass only available finite ROI rows")
    cfg, spec = settings_for(base_config, arm, ev.shape[1] if arm == "normalized" else TARGET_POINTS)
    values = {m: np.full(20, np.nan) for m in methods}
    reasons = {m: ["structurally missing ROI"] * 20 for m in methods}
    info = {"settings": spec, "roi_names": list(names)}
    indices = [ROIS.index(name) for name in names]
    local_pairs = [(s, t, PAIRS.index((indices[s], indices[t])))
                   for s in range(len(ev)) for t in range(len(ev)) if s != t]

    def fail(method, message):
        for _, _, pi in local_pairs:
            reasons[method][pi] = str(message)

    if "gc" in methods:
        try:
            gc = _gc_module()
            spectral = gc.compute_pairwise_gc(
                ev, order=spec["gc_order"], freq=np.array(spec["gc_frequency_grid"]),
                sfreq=spec["sample_rate"])
            matrix = gc.average_gc_over_band(spectral, np.array(spec["gc_frequency_grid"]),
                                             f_low=spec["gc_band"][0], f_high=spec["gc_band"][1])
            for s, t, pi in local_pairs:
                values["gc"][pi] = matrix[s, t]
                reasons["gc"][pi] = "" if np.isfinite(matrix[s, t]) else "GC unavailable"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            fail("gc", exc)

    p4 = get_p4()
    meta = None
    if set(methods) & {"phase4", "method3_ng"}:
        try:
            matrix, _, meta = p4.compute_amplitude_conditional_dste_matrix(
                ev, cfg, list(names), history_training_data=tr)
            info["symbolic"] = {k: meta.get(k) for k in (
                "embedding_delay", "embedding_dimension", "k0", "nDis", "history_lags")}
            for s, t, pi in local_pairs:
                if "phase4" in methods:
                    values["phase4"][pi] = matrix[s, t]
                    reasons["phase4"][pi] = "" if np.isfinite(matrix[s, t]) else "insufficient_joint_table_samples"
                if "method3_ng" in methods:
                    value = observed_symbolic(meta, s, t, spec["u_max"])
                    values["method3_ng"][pi] = value
                    reasons["method3_ng"][pi] = "" if np.isfinite(value) else "insufficient_joint_table_samples"
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            for m in set(methods) & {"phase4", "method3_ng"}:
                fail(m, exc)

    continuous_methods = [m for m in methods if m.startswith("ng_free")]
    if continuous_methods:
        try:
            prepared = prepare_continuous(ev, tr, cfg, p4)
            lags = prepared["history_lags"]
            info["continuous"] = {k: prepared[k] for k in ("tau", "span", "theiler", "history_lags")}
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            for m in continuous_methods:
                fail(m, exc)
            return values, reasons, info
        for s, t, pi in local_pairs:
            try:
                pair = pair_inputs(prepared, s, t, lags=lags)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                for m in continuous_methods:
                    reasons[m][pi] = str(exc)
                continue
            for m in continuous_methods:
                try:
                    result = ksg_arm_inference(m, prepared, pair, lags, {}, scalar_future=True,
                                               seed=seed + pi, settings=cp_settings(cfg))
                    value = float(result["observed"]["cmi_nats"]) if result["available"] else np.nan
                    values[m][pi] = value
                    reasons[m][pi] = "" if np.isfinite(value) else result.get("invalid_reason", "unavailable")
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    reasons[m][pi] = str(exc)
    return values, reasons, info
