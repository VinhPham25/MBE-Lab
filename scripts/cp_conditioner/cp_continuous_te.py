"""NG-free KSG TE with CP-compressed conditioner histories (research arm, not production).

Replaces ONLY the PCA step on the conditioner block of `continuous_joint_te.pair_inputs`.
Source x, target y, own past yp, scaling, Theiler exclusion and the Method-3 surrogate draws are
reused unchanged. Surrogates modify only y/yp, so the conditioner scores are computed once per
pair and are identical across draws.

Compressor interface (so Tucker etc. can be added later as another class):
    fit(train_tensor)            -> state (frozen; training window only)
    apply(state, window_tensor)  -> scores (rows, n_scores), standardized with TRAINING scales
Tensor axes: rows (time) x conditioner ROI x embedding coordinate x lag.
"""
from __future__ import annotations

import numpy as np

from continuous_joint_te import estimator_inputs, ksg_cmi
from cp_conditioner.cp_decomposition import CPError, cp_als, project_scores

DEFAULTS = dict(ranks=[2, 3], n_lags=3, lag_step="d_tau", lag_step_max=50, n_restarts=5, max_iter=500, tol=1e-6,
                als_ridge=1e-2, projection_ridge=1e-8, seed=20261107, degeneracy_congruence=0.8,
                max_projection_condition=1e8, min_fit=1e-6)


def cp_settings(config):
    block = dict(DEFAULTS)
    block.update((config.get("stage_e_transfer_entropy", {}) or {}).get("cp_conditioner", {}) or {})
    return block


def lag_step(prepared, settings):
    """Spacing between a ROI's lags: d*tau (contiguous tiling), capped so the grid fits in [1, u_max]."""
    step = settings["lag_step"]
    step = int(prepared["d"]) * int(prepared["tau"]) if step == "d_tau" else int(step)
    cap = settings.get("lag_step_max")
    return max(1, min(step, int(cap)) if cap else step)


def lag_grid(center, step, n_lags, u_max):
    """n_lags lags spaced by `step`, centred on the selected lag when possible and ALWAYS containing it.

    Near the boundaries the grid slides (in whole steps) instead of recentring, so the lag used by
    the NG-free 'full' conditioner is never dropped from the tensor.
    """
    center, step, n_lags, u_max = int(center), int(step), int(n_lags), int(u_max)
    if n_lags < 1 or step < 1 or not 1 <= center <= u_max:
        raise CPError("invalid_lag_grid", f"center={center} step={step} n_lags={n_lags}")
    before = min((n_lags - 1) // 2, (center - 1) // step)
    after = n_lags - 1 - before
    if center + after * step > u_max:
        after = (u_max - center) // step
        before = n_lags - 1 - after
    if before > (center - 1) // step:
        raise CPError("lag_range_too_small", f"{n_lags} lags x step {step} around {center} vs u_max {u_max}")
    return center + step * np.arange(-before, after + 1)


def conditioner_tensor(vectors, prepared, src, tgt, lags, settings):
    """(rows, n_conditioners, d, n_lags) tensor of conditioner histories for one pair."""
    regions = [r for r in range(len(vectors)) if r not in (src, tgt)]
    if not regions:
        raise CPError("no_conditioners", "fewer than 3 valid ROIs")
    step = lag_step(prepared, settings)
    u_max = int(prepared["u_max"])
    t = np.arange(u_max, len(vectors[0]))
    slabs = []
    for r in regions:
        grid = lag_grid(int(lags[r, tgt]), step, settings["n_lags"], u_max)
        slabs.append(np.stack([vectors[r][t - g] for g in grid], axis=-1))  # rows, d, n_lags
    return np.stack(slabs, axis=1)  # rows, ROI, d, n_lags


class CPCompressor:
    name = "cp"

    def __init__(self, rank, settings):
        self.rank, self.settings = int(rank), settings

    def fit(self, train_tensor):
        s = self.settings
        mean, sd = train_tensor.mean(axis=0), train_tensor.std(axis=0)
        if np.any(sd <= 1e-12):
            raise CPError("constant_feature", "conditioner fiber has no variance in training window")
        fit = cp_als(((train_tensor - mean) / sd), self.rank, n_restarts=s["n_restarts"],
                     max_iter=s["max_iter"], tol=s["tol"], ridge=s["als_ridge"], seed=s["seed"],
                     degeneracy_congruence=s["degeneracy_congruence"], min_fit=s["min_fit"])
        state = dict(mean=mean, sd=sd, factors=fit["factors"], fit=fit["fit"], sweeps=fit["sweeps"],
                     congruence=fit["congruence"], n_restarts_ok=fit["n_restarts_ok"])
        train_scores = self._project(state, train_tensor)
        state["score_mean"], state["score_sd"] = train_scores.mean(axis=0), train_scores.std(axis=0)
        if np.any(state["score_sd"] <= 1e-12):
            raise CPError("constant_score", "CP score has no variance in training window")
        return state

    def _project(self, state, tensor):
        return project_scores((tensor - state["mean"]) / state["sd"], state["factors"],
                              ridge=self.settings["projection_ridge"],
                              max_condition=self.settings["max_projection_condition"])

    def apply(self, state, window_tensor):
        return (self._project(state, window_tensor) - state["score_mean"]) / state["score_sd"]


COMPRESSORS = {"cp": CPCompressor}


def fit_pair_state(prepared, pair, lags, compressor):
    """Fit on TRAINING histories only, then score the evaluation window once."""
    src, tgt = pair["source"], pair["target"]
    settings = compressor.settings
    train = conditioner_tensor(prepared["training_vectors"], prepared, src, tgt, lags, settings)
    window = conditioner_tensor(prepared["vectors"], prepared, src, tgt, lags, settings)
    state = compressor.fit(train)
    scores = compressor.apply(state, window)
    if len(scores) != len(pair["t"]):
        raise CPError("row_misalignment", f"{len(scores)} vs {len(pair['t'])}")
    state["scores"] = scores
    state["diagnostics"] = dict(rank=compressor.rank, cp_fit=state["fit"], sweeps=state["sweeps"],
                                congruence=state["congruence"], n_restarts_ok=state["n_restarts_ok"],
                                tensor_shape=list(train.shape[1:]))
    return state


def cp_estimator_inputs(pair, state, *, target_envelope=None, scalar_future=False):
    """x, y, [yp, cp_scores]; x/y/yp scaling and surrogate rebuild reuse `estimator_inputs`."""
    x, y, context = estimator_inputs(pair, "full", target_envelope=target_envelope,
                                     scalar_future=scalar_future)
    yp_dim = pair["yp"].shape[1]
    return x, y, np.column_stack([context[:, :yp_dim], state["scores"]])


def cp_continuous_inference(pair, state, log_draws, *, scalar_future, seed):
    """Mirror of validate_continuous_joint_te.continuous_inference with CP conditioners."""
    result = {"available": False, "nulls": {}, "cp": state["diagnostics"]}
    theiler, times = pair["prepared"]["theiler"], pair["times"]
    try:
        x, y, z = cp_estimator_inputs(pair, state, scalar_future=scalar_future)
        result["observed"] = ksg_cmi(x, y, z, theiler=theiler, times=times, seed=seed)
        if not np.isfinite(result["observed"]["cmi_nats"]):
            raise ValueError("Nonfinite observed CMI")
        result["available"] = True
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["invalid_reason"] = str(exc)
        return result
    observed = result["observed"]["cmi_nats"]
    for name, draws in log_draws.items():
        null = {"available": False}
        result["nulls"][name] = null
        try:
            if draws is None or len(draws) < 1:
                raise ValueError("No target-law draws")
            distribution = []
            for i, draw in enumerate(draws):
                sx, sy, sz = cp_estimator_inputs(pair, state, target_envelope=np.exp(draw),
                                                 scalar_future=scalar_future)
                distribution.append(ksg_cmi(sx, sy, sz, theiler=theiler, times=times,
                                            seed=seed + i + 1)["cmi_nats"])
            if not np.isfinite(distribution).all():
                raise ValueError("Nonfinite surrogate CMI")
            null.update(available=True, distribution_nats=distribution,
                        mean_nats=float(np.mean(distribution)),
                        p_value=(1 + int(np.count_nonzero(np.asarray(distribution) >= observed)))
                                / (len(distribution) + 1))
        except (ValueError, np.linalg.LinAlgError) as exc:
            null["invalid_reason"] = str(exc)
    return result


def cp_pair_inference(prepared, pair, lags, rank, settings, log_draws, *, scalar_future, seed):
    """One-call entry: fit CP on training, then observed + null KSG. CPError -> unavailable + reason."""
    try:
        state = fit_pair_state(prepared, pair, lags, CPCompressor(rank, settings))
    except CPError as exc:
        return {"available": False, "nulls": {}, "invalid_reason": f"cp:{exc}", "cp_reason": exc.reason}
    return cp_continuous_inference(pair, state, log_draws, scalar_future=scalar_future, seed=seed)
